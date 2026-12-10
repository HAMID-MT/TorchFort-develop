#include <mpi.h>
#include <filesystem>
#include <iostream>
#include <set>
#include <cmath>
#include <stdexcept>

#include "internal/rl/replay_buffer.h"

using torchfort::rl::UniformReplayBuffer;
using torchfort::rl::RewardReductionMode;

constexpr int AGENTS = 4;
constexpr float GAMMA = 0.995f;

void require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

void insert(UniformReplayBuffer& b,
            int step,
            float reward,
            bool terminal,
            int terminal_agent=-1)
{
    auto opt =
        torch::TensorOptions().dtype(torch::kFloat32);

    auto env=torch::arange(AGENTS,opt);

    auto s=(100*step+env).reshape({AGENTS,1});
    auto a=env.reshape({AGENTS,1});
    auto sp=s+100;

    auto r=torch::full({AGENTS},reward,opt);

    auto d=torch::full(
        {AGENTS},terminal ? 1.f : 0.f,opt);

    if (terminal_agent>=0)
        d[terminal_agent]=1.f;

    b.update(s,a,sp,r,d);
}

float reward5(float r)
{
    float value=0.f;

    for(int k=0;k<5;++k)
        value+=std::pow(GAMMA,k)*r;

    return value;
}

void check_sample(
    UniformReplayBuffer& b,
    int start,
    int length,
    float reward,
    float terminal,
    int agents=4)
{
    auto sample=b.sample(1024);

    auto s=std::get<0>(sample).flatten();
    auto a=std::get<1>(sample).flatten();
    auto sp=std::get<2>(sample).flatten();
    auto r=std::get<3>(sample).flatten();
    auto d=std::get<4>(sample).flatten();

    std::set<int> observed;
    int counts[AGENTS]={0,0,0,0};

    for(int i=0;i<1024;++i)
    {
        int e=a[i].item<int>();

        require(e>=0 && e<AGENTS,"Agent index");

        observed.insert(e);
        counts[e]++;

        require(
            s[i].item<int>()==100*start+e,
            "Incorrect start state"
        );

        require(
            sp[i].item<int>()==100*(start+length)+e,
            "Incorrect next state"
        );

        require(
            std::abs(r[i].item<float>()-reward)<1e-4,
            "Incorrect reward"
        );

        require(
            d[i].item<float>()==terminal,
            "Incorrect terminal flag"
        );
    }

    require(
        observed.size()==static_cast<size_t>(agents),
        "Missing eligible agents"
    );

    if(agents==AGENTS)
    {
        for(int e=0;e<AGENTS;++e)
            require(
                counts[e]>150 && counts[e]<370,
                "Unexpected sampling imbalance"
            );
    }
    else if(agents==3)
    {
        require(counts[0]==0,"Invalid terminal agent sampled");
    }
}

void require_not_ready(UniformReplayBuffer& b)
{
    require(!b.isReady(),"Premature readiness");

    bool rejected=false;

    try {
        b.sample(8);
    }
    catch(const std::runtime_error&) {
        rejected=true;
    }

    require(rejected,"Unsafe sampling accepted");
}

int main(int argc,char** argv)
{
    require(argc==2,"Checkpoint directory required");

    torch::set_num_threads(1);

    using Mode=RewardReductionMode;

    // N1: every agent in the first batch is eligible.

    UniformReplayBuffer b1(
        64,4,AGENTS,GAMMA,1,Mode::Sum,-1);

    b1.setSeed(123);

    insert(b1,0,2.f,false);

    require(b1.isReady(),"N1 readiness");

    check_sample(b1,0,1,2.f,0.f);

    std::cout<<"N1_UNIFORM_SAMPLING=PASS\n";

    // N5: insufficient history must not be sampled.

    UniformReplayBuffer b5(
        64,16,AGENTS,GAMMA,5,Mode::Sum,-1);

    b5.setSeed(123);

    for(int k=0;k<4;++k)
        insert(b5,k,1.f,false);

    require_not_ready(b5);

    std::cout<<"N5_INSUFFICIENT_HISTORY=PASS\n";

    insert(b5,4,1.f,false);

    require(b5.isReady(),"N5 readiness");

    check_sample(b5,0,5,reward5(1.f),0.f);

    std::cout<<"N5_REWARD_STATE_SAMPLING=PASS\n";

    // Terminal at the final position is valid.

    b5.reset();

    for(int k=0;k<5;++k)
        insert(b5,k,1.f,k==4);

    check_sample(b5,0,5,reward5(1.f),1.f);

    std::cout<<"N5_FINAL_TERMINAL=PASS\n";

    // Reject terminal boundaries at each earlier position.

    for(int terminal=0;terminal<4;++terminal)
    {
        b5.reset();

        for(int k=0;k<5;++k)
            insert(b5,k,1.f,k==terminal);

        require_not_ready(b5);
    }

    std::cout<<"N5_ALL_EARLY_BOUNDARIES=PASS\n";

    // Different terminal flags for different agents.

    b5.reset();

    for(int k=0;k<5;++k)
        insert(b5,k,1.f,false,k==0 ? 0 : -1);

    require(b5.isReady(),"Mixed-agent readiness");

    check_sample(b5,0,5,reward5(1.f),0.f,3);

    std::cout<<"N5_AGENT_SPECIFIC_BOUNDARY=PASS\n";

    // No-skip mode must truncate, not cross an episode.

    UniformReplayBuffer no_skip(
        64,20,AGENTS,GAMMA,5,Mode::SumNoSkip,-1);

    insert(no_skip,0,1.f,true);

    for(int k=1;k<5;++k)
        insert(no_skip,k,100.f,false);

    check_sample(no_skip,0,1,1.f,1.f);

    std::cout<<"N5_NO_SKIP_TRUNCATION=PASS\n";

    // Capacity and eviction:
    // only five batches can be retained.

    UniformReplayBuffer ring(
        20,16,AGENTS,GAMMA,5,Mode::Sum,-1);

    insert(ring,0,1.f,true);

    for(int k=1;k<5;++k)
        insert(ring,k,100.f,false);

    require_not_ready(ring);

    insert(ring,5,100.f,false);

    require(ring.getSize()==5,"Eviction capacity");

    check_sample(ring,1,5,reward5(100.f),0.f);

    std::cout<<"N5_EVICTION=PASS\n";

    // Restore from the unchanged archive format.

    ring.save(argv[1]);

    UniformReplayBuffer restored(
        20,16,AGENTS,GAMMA,5,Mode::Sum,-1);

    restored.load(argv[1]);

    require(restored.getSize()==5,"Restore size");

    check_sample(restored,1,5,reward5(100.f),0.f);

    std::cout<<"N5_CHECKPOINT_RESTORE=PASS\n";

    // Invalid horizon relative to buffer capacity.

    bool rejected=false;

    try {
        UniformReplayBuffer bad(
            16,4,AGENTS,GAMMA,5,Mode::Sum,-1);
    }
    catch(const std::invalid_argument&) {
        rejected=true;
    }

    require(rejected,"Invalid capacity accepted");

    std::cout<<"N5_INVALID_CAPACITY=PASS\n";

    std::cout<<"ALL_REPLAY_REGRESSION_TESTS=PASS\n";

    return 0;
}
