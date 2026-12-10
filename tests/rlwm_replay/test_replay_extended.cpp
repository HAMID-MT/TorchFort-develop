#include <mpi.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>
#include <cmath>
#include <stdexcept>

#include "internal/rl/replay_buffer.h"

using torchfort::rl::UniformReplayBuffer;
using Mode = torchfort::rl::RewardReductionMode;

constexpr int AGENTS = 4;
constexpr int CAPACITY = 9;
constexpr float GAMMA = 0.995f;

void require(bool ok,const char* msg)
{
    if (!ok) throw std::runtime_error(msg);
}

bool terminal(int k,int e)
{
    switch(e)
    {
        case 0: return k%7==3;
        case 1: return k%5==1;
        case 2: return k%6==5;
        default: return k%8==0;
    }
}

float reward(int k,int e)
{
    return 1.f+k+0.25f*e;
}

void insert(UniformReplayBuffer& b,int k)
{
    auto opt=torch::TensorOptions().dtype(torch::kFloat32);

    auto env=torch::arange(AGENTS,opt);

    auto s=(100*k+env).reshape({AGENTS,1});
    auto a=env.reshape({AGENTS,1});
    auto sp=s+100;

    auto r=torch::zeros({AGENTS},opt);
    auto d=torch::zeros({AGENTS},opt);

    for(int e=0;e<AGENTS;++e)
    {
        r[e]=reward(k,e);
        d[e]=terminal(k,e)?1.f:0.f;
    }

    b.update(s,a,sp,r,d);
}

bool skip_mode(Mode mode)
{
    return mode==Mode::Sum ||
           mode==Mode::Mean ||
           mode==Mode::WeightedMean;
}

struct Expected
{
    int next_state;
    float reward;
    float done;
};

using Oracle=std::map<int,Expected>;

Oracle reference(
    int first,
    int last,
    int nstep,
    Mode mode)
{
    Oracle result;

    for(int k=first;k+nstep-1<=last;++k)
    {
        for(int e=0;e<AGENTS;++e)
        {
            double r=0;
            double norm=0;
            int count=0;
            bool done=false;

            for(int j=0;j<nstep;++j)
            {
                double w=std::pow(GAMMA,j);

                r+=w*reward(k+j,e);
                norm+=w;
                ++count;

                done=terminal(k+j,e);

                if(done) break;
            }

            if(skip_mode(mode) && count!=nstep)
                continue;

            if(mode==Mode::Mean ||
               mode==Mode::MeanNoSkip)
                r/=count;

            if(mode==Mode::WeightedMean ||
               mode==Mode::WeightedMeanNoSkip)
                r/=norm;

            result.emplace(
                100*k+e,
                Expected{
                    100*(k+count)+e,
                    static_cast<float>(r),
                    done?1.f:0.f
                }
            );
        }
    }

    return result;
}

void verify(
    UniformReplayBuffer& b,
    int first,
    int last,
    int nstep,
    Mode mode)
{
    auto expected=reference(
        first,last,nstep,mode
    );

    require(!expected.empty(),"Empty reference");

    require(b.isReady(),"Expected ready buffer");

    constexpr int BATCH=4096;

    auto sample=b.sample(BATCH);

    auto s=std::get<0>(sample).flatten();
    auto a=std::get<1>(sample).flatten();
    auto sp=std::get<2>(sample).flatten();
    auto r=std::get<3>(sample).flatten();
    auto d=std::get<4>(sample).flatten();

    std::map<int,int> counts;

    for(int i=0;i<BATCH;++i)
    {
        int id=s[i].item<int>();

        auto it=expected.find(id);

        require(
            it!=expected.end(),
            "Invalid starting transition sampled"
        );

        auto v=it->second;

        require(
            a[i].item<int>()==id%100,
            "Incorrect agent identity"
        );

        require(
            sp[i].item<int>()==v.next_state,
            "Incorrect next state"
        );

        require(
            std::abs(
                r[i].item<float>()-v.reward
            )<2e-4,
            "Incorrect discounted reward"
        );

        require(
            d[i].item<float>()==v.done,
            "Incorrect terminal flag"
        );

        ++counts[id];
    }

    require(
        counts.size()==expected.size(),
        "Not all eligible transitions sampled"
    );

    double p=1.0/expected.size();
    double mu=BATCH*p;
    double sigma=std::sqrt(BATCH*p*(1-p));

    for(auto& entry:expected)
    {
        require(
            std::abs(counts[entry.first]-mu)
                <=6*sigma+2,
            "Sampling frequency outside tolerance"
        );
    }
}

int main(int argc,char** argv)
{
    require(argc==2,"Output path required");

    torch::set_num_threads(1);

    // N1 with multiple starts, including terminal states.

    UniformReplayBuffer b1(
        CAPACITY*AGENTS,AGENTS,AGENTS,
        GAMMA,1,Mode::Sum,-1);

    b1.setSeed(321);

    for(int k=0;k<CAPACITY;++k)
        insert(b1,k);

    verify(b1,0,8,1,Mode::Sum);

    std::cout<<"N1_MULTIPLE_STARTS=PASS\n";

    // All supported reward-reduction modes.

    const std::vector<Mode> modes={
        Mode::Sum,
        Mode::Mean,
        Mode::WeightedMean,
        Mode::SumNoSkip,
        Mode::MeanNoSkip,
        Mode::WeightedMeanNoSkip
    };

    for(auto mode:modes)
    {
        UniformReplayBuffer b(
            CAPACITY*AGENTS,
            AGENTS,
            AGENTS,
            GAMMA,5,mode,-1
        );

        b.setSeed(123);

        for(int k=0;k<9;++k)
            insert(b,k);

        verify(b,0,8,5,mode);

        // First series of evictions.

        for(int k=9;k<14;++k)
            insert(b,k);

        require(
            b.getSize()==CAPACITY,
            "Incorrect replay capacity"
        );

        verify(b,5,13,5,mode);

        // Further evictions.

        for(int k=14;k<19;++k)
            insert(b,k);

        verify(b,10,18,5,mode);

        // Restore into a previously populated buffer.

        auto path=std::filesystem::path(argv[1]) /
            ("mode_"+std::to_string(int(mode)));

        b.save(path.string());

        UniformReplayBuffer restored(
            CAPACITY*AGENTS,
            AGENTS,
            AGENTS,
            GAMMA,5,mode,-1
        );

        restored.setSeed(123);

        for(int k=0;k<9;++k)
            insert(restored,k);

        restored.load(path.string());

        require(
            restored.getSize()==CAPACITY,
            "Incorrect restored capacity"
        );

        verify(restored,10,18,5,mode);

        restored.reset();

        require(
            restored.getSize()==0 &&
            !restored.isReady(),
            "Reset failed"
        );

        std::cout
            <<"MODE="<<int(mode)
            <<" SAMPLING_EVICTION_RESTORE=PASS\n";
    }

    std::cout
        <<"ALL_EXTENDED_REPLAY_TESTS=PASS\n";

    return 0;
}
