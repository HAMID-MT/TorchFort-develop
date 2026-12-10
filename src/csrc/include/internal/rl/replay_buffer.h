/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <algorithm>
#include <deque>
#include <vector>
#include <random>
#include <tuple>

#include <torch/torch.h>

#include "internal/defines.h"
#include "internal/rl/rl.h"

namespace torchfort {

namespace rl {

using BufferEntry = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

enum RewardReductionMode { Sum = 1, Mean = 2, WeightedMean = 3, SumNoSkip = 4, MeanNoSkip = 5, WeightedMeanNoSkip = 6 };

// abstract base class for replay buffer
class ReplayBuffer {
public:
  // disable copy constructor
  ReplayBuffer(const ReplayBuffer&) = delete;
  // base constructor
  ReplayBuffer(size_t max_size, size_t min_size, size_t n_envs, int device)
      : max_size_(max_size / n_envs), min_size_(min_size / n_envs), n_envs_(n_envs), device_(get_device(device)) {
    // some asserts
    if ((max_size < n_envs) || (min_size < n_envs)) {
      throw std::runtime_error("ReplayBuffer::ReplayBuffer: Error, make sure the buffer min and max buffer sizes are "
                               "bigger than or equal to the number of environments");
    }
  }

  // accessor functions
  size_t getMinSize() const { return min_size_ * n_envs_; }
  size_t getMaxSize() const { return max_size_ * n_envs_; }
  size_t nEnvs() const { return n_envs_; }

  // virtual functions
  virtual void update(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor) = 0;
  // sample element randomly
  virtual std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sample(int) = 0;
  // get specific element
  virtual BufferEntry get(int) = 0;
  // helper functions
  virtual bool isReady() const = 0;
  virtual void reset() = 0;
  virtual size_t getSize() const = 0;
  virtual void setSeed(unsigned int seed) = 0;
  virtual void printInfo() const = 0;
  virtual void save(const std::string& fname) const = 0;
  virtual void load(const std::string& fname) = 0;
  virtual torch::Device device() const = 0;

protected:
  size_t max_size_;
  size_t min_size_;
  size_t n_envs_;
  torch::Device device_;
};

class UniformReplayBuffer : public ReplayBuffer, public std::enable_shared_from_this<ReplayBuffer> {

public:
  // constructor
  UniformReplayBuffer(size_t max_size, size_t min_size, size_t n_envs, float gamma, int nstep,
                      RewardReductionMode reward_reduction_mode, int device)
      : ReplayBuffer(max_size, min_size, n_envs, device), rng_(), gamma_(gamma), nstep_(nstep) {

    if (nstep_ < 1 ||
        static_cast<size_t>(nstep_) > max_size_) {
      throw std::invalid_argument("Invalid replay nstep");
    }

    // set up reward reduction mode
    skip_incomplete_steps_ = true;
    if (reward_reduction_mode == RewardReductionMode::MeanNoSkip) {
      reward_reduction_mode_ = RewardReductionMode::Mean;
      skip_incomplete_steps_ = false;
    } else if (reward_reduction_mode == RewardReductionMode::WeightedMeanNoSkip) {
      reward_reduction_mode_ = RewardReductionMode::WeightedMean;
      skip_incomplete_steps_ = false;
    } else if (reward_reduction_mode == RewardReductionMode::SumNoSkip) {
      reward_reduction_mode_ = RewardReductionMode::Sum;
      skip_incomplete_steps_ = false;
    } else {
      reward_reduction_mode_ = reward_reduction_mode;
    }
  }

  // disable copy constructor
  UniformReplayBuffer(const UniformReplayBuffer&) = delete;

  // update
  void update(torch::Tensor s, torch::Tensor a, torch::Tensor sp, torch::Tensor r, torch::Tensor d) {

    // add no grad guard
    torch::NoGradGuard no_grad;

    if ((s.sizes()[0] != n_envs_) || (a.sizes()[0] != n_envs_) || (sp.sizes()[0] != n_envs_)) {
      throw std::runtime_error("UniformReplayBuffer::update: the size of the leading dimension of tensors s, a and sp "
                               "has to be equal to the number of environments");
    }
    if ((r.sizes()[0] != n_envs_) || (d.sizes()[0] != n_envs_)) {
      throw std::runtime_error("UniformReplayBuffer::update: tensors r and d have to be one dimensional and the size "
                               "has to be equal to the number of environments");
    }

    // clone the tensors and move to device
    auto sc = s.to(device_, s.dtype(), /* non_blocking = */ false, /* copy = */ true);
    auto ac = a.to(device_, a.dtype(), /* non_blocking = */ false, /* copy = */ true);
    auto spc = sp.to(device_, sp.dtype(), /* non_blocking = */ false, /* copy = */ true);
    auto rc = r.to(device_, r.dtype(), /* non_blocking = */ false, /* copy = */ true);
    auto dc = d.to(device_, d.dtype(), /* non_blocking = */ false, /* copy = */ true);

    if (usesEligibilityCache()) {
      auto dc_cpu = dc.to(torch::kCPU)
                       .to(torch::kFloat32)
                       .contiguous()
                       .view({-1});

      if (dc_cpu.numel() != static_cast<int64_t>(n_envs_)) {
        throw std::invalid_argument("Invalid terminal tensor size");
      }

      std::vector<unsigned char> flags(n_envs_);
      auto ptr = dc_cpu.data_ptr<float>();

      for (size_t e = 0; e < n_envs_; ++e) {
        flags[e] = std::abs(ptr[e] - 1.f) < 1.e-6;
      }

      terminal_batches_.push_back(std::move(flags));
    }

    // add the newest element to the back
    buffer_.push_back(std::make_tuple(sc, ac, spc, rc, dc));

    // if we reached max size already, remove the oldest element
    if (buffer_.size() > max_size_) {
      buffer_.pop_front();

      if (usesEligibilityCache()) {
        terminal_batches_.pop_front();
        eligible_count_ -= eligible_envs_.front().size();
        eligible_envs_.pop_front();
      }
    }

    if (usesEligibilityCache() &&
        buffer_.size() >= static_cast<size_t>(nstep_)) {

      const size_t start =
          buffer_.size() - static_cast<size_t>(nstep_);

      std::vector<size_t> eligible;

      for (size_t e = 0; e < n_envs_; ++e) {
        bool valid = true;

        // A terminal flag is allowed only at the
        // final transition of a complete rollout.
        for (int off = 0; off < nstep_ - 1; ++off) {
          if (terminal_batches_[start + off][e]) {
            valid = false;
            break;
          }
        }

        if (valid) eligible.push_back(e);
      }

      eligible_count_ += eligible.size();
      eligible_envs_.push_back(std::move(eligible));
    }
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> sample(int batch_size) {

    if (batch_size <= 0 || !isReady()) {
      throw std::runtime_error(
          "UniformReplayBuffer::sample: replay not ready");
    }

    // add no grad guard
    torch::NoGradGuard no_grad;

    // we need those
    torch::Tensor stens, atens, sptens, rtens, dtens;
    auto stens_list = std::vector<torch::Tensor>(batch_size);
    auto atens_list = std::vector<torch::Tensor>(batch_size);
    auto sptens_list = std::vector<torch::Tensor>(batch_size);
    auto rtens_list = std::vector<torch::Tensor>(batch_size);
    auto dtens_list = std::vector<torch::Tensor>(batch_size);

    // we need the tensor options too
    auto options = torch::TensorOptions().dtype(torch::kFloat32);

    const size_t starts =
        buffer_.size() - static_cast<size_t>(nstep_) + 1;

    std::vector<size_t> cumulative;

    if (usesEligibilityCache()) {
      cumulative.reserve(eligible_envs_.size());
      size_t count = 0;

      for (const auto& envs : eligible_envs_) {
        count += envs.size();
        cumulative.push_back(count);
      }

      if (eligible_envs_.size() != starts ||
          count != eligible_count_) {
        throw std::logic_error("Invalid replay eligibility cache");
      }
    }

    const size_t total = usesEligibilityCache()
        ? eligible_count_ : starts * n_envs_;

    std::uniform_int_distribution<size_t>
        uniform_dist(0, total - 1);

    int sample = 0;
    while (sample < batch_size) {

      const size_t glob_idx = uniform_dist(rng_);

      int64_t env_idx;
      int64_t step_idx;

      if (usesEligibilityCache()) {
        auto it = std::upper_bound(
            cumulative.begin(), cumulative.end(), glob_idx);

        step_idx = it - cumulative.begin();

        const size_t offset =
            step_idx == 0 ? 0 : cumulative[step_idx - 1];

        env_idx = eligible_envs_[step_idx][glob_idx - offset];

      } else {
        env_idx = glob_idx % n_envs_;
        step_idx = glob_idx / n_envs_;
      }

      // emit the sample at index
      std::tie(stens, atens, sptens, rtens, dtens) = buffer_.at(step_idx);

      // extract values at env index
      stens_list[sample] = stens.index({env_idx, "..."}).clone();
      atens_list[sample] = atens.index({env_idx, "..."}).clone();
      sptens_list[sample] = sptens.index({env_idx, "..."}).clone();
      rtens_list[sample] = rtens.index({env_idx}).clone();
      dtens_list[sample] = dtens.index({env_idx}).clone();

      // Stop accumulating immediately at a terminal transition.
      float r_norm = 1.f;
      int r_count = 1;

      if (nstep_ > 1) {
        auto terminal_at = [&](size_t off) {
          if (usesEligibilityCache()) {
            return terminal_batches_[step_idx + off][env_idx] != 0;
          }

          return std::abs(
              dtens.index({env_idx}).item<float>() - 1.f
          ) < 1.e-6;
        };

        bool terminal = terminal_at(0);

        for (int off = 1; off < nstep_ && !terminal; ++off) {

          std::tie(stens, atens, sptens, rtens, dtens) =
              buffer_.at(step_idx + off);

          sptens_list[sample] =
              sptens.index({env_idx, "..."}).clone();

          const auto gamma_eff =
              static_cast<float>(std::pow(gamma_, off));

          rtens_list[sample] +=
              gamma_eff * rtens.index({env_idx});

          r_norm += gamma_eff;
          r_count++;

          terminal = terminal_at(off);
        }

        if (skip_incomplete_steps_ && r_count != nstep_) {
          throw std::logic_error(
              "Incomplete rollout in replay eligibility cache");
        }

        dtens_list[sample] = torch::full_like(
            dtens_list[sample], terminal ? 1.f : 0.f);

      }

      // reward normalization if requested:
      // mean mode is useful for infinite episodes
      // where there is no final reward
      switch (reward_reduction_mode_) {
      case RewardReductionMode::Mean:
        rtens_list[sample] /= static_cast<float>(r_count);
        break;
      case RewardReductionMode::WeightedMean:
        rtens_list[sample] /= r_norm;
        break;
      }

      // increase sample index
      sample++;
    }

    // stack the lists
    stens = torch::stack(stens_list, 0).clone();
    atens = torch::stack(atens_list, 0).clone();
    sptens = torch::stack(sptens_list, 0).clone();
    rtens = torch::stack(rtens_list, 0).clone();
    dtens = torch::stack(dtens_list, 0).clone();

    return std::make_tuple(stens, atens, sptens, rtens, dtens);
  }

  BufferEntry get(int index) {

    // sanity checks
    if ((index < 0) || (index >= buffer_.size())) {
      throw std::runtime_error("UniformReplayBuffer::get: index " + std::to_string(index) + " out of bounds [0, " +
                               std::to_string(buffer_.size()) + ").");
    }

    // add no grad guard
    torch::NoGradGuard no_grad;

    // emit the sample at index
    torch::Tensor stens, atens, sptens, rtens, dtens;
    std::tie(stens, atens, sptens, rtens, dtens) = buffer_.at(index);

    return std::make_tuple(stens, atens, sptens, rtens, dtens);
  }

  // check functions
  bool isReady() const {
    return buffer_.size() >= min_size_ &&
           buffer_.size() >= static_cast<size_t>(nstep_) &&
           (!usesEligibilityCache() || eligible_count_ > 0);
  }

  void reset() {
    buffer_.clear();
    terminal_batches_.clear();
    eligible_envs_.clear();
    eligible_count_ = 0;

    return;
  }

  size_t getSize() const { return buffer_.size(); }

  void setSeed(unsigned int seed) { rng_.seed(seed); }

  // save and restore
  void save(const std::string& fname) const {
    // create an ordered dict with the buffer contents:
    std::vector<torch::Tensor> s_data, a_data, sp_data, r_data, d_data;
    for (size_t index = 0; index < buffer_.size(); ++index) {
      torch::Tensor s, a, sp, r, d;
      std::tie(s, a, sp, r, d) = buffer_.at(index);
      s_data.push_back(s.to(torch::kCPU));
      a_data.push_back(a.to(torch::kCPU));
      sp_data.push_back(sp.to(torch::kCPU));
      r_data.push_back(r.to(torch::kCPU));
      d_data.push_back(d.to(torch::kCPU));
    }

    // create subdirectory:
    using namespace torchfort;
    std::filesystem::path root_dir(fname);

    if (!std::filesystem::exists(root_dir)) {
      bool rv = std::filesystem::create_directory(root_dir);
      if (!rv) {
        throw std::runtime_error("UniformReplayBuffer::save: uable to create directory " + root_dir.native() + ".");
      }
    }

    // save the buffer:
    torch::save(s_data, root_dir / "s_data.pt");
    torch::save(sp_data, root_dir / "sp_data.pt");
    torch::save(a_data, root_dir / "a_data.pt");
    torch::save(r_data, root_dir / "r_data.pt");
    torch::save(d_data, root_dir / "d_data.pt");

    return;
  }

  void load(const std::string& fname) {
    // get vectors for buffers:
    std::vector<torch::Tensor> s_data, a_data, sp_data, r_data, d_data;

    using namespace torchfort;
    std::filesystem::path root_dir(fname);

    torch::load(s_data, root_dir / "s_data.pt");
    torch::load(a_data, root_dir / "a_data.pt");
    torch::load(sp_data, root_dir / "sp_data.pt");
    torch::load(r_data, root_dir / "r_data.pt");
    torch::load(d_data, root_dir / "d_data.pt");

    // Rebuild eligibility from saved terminal flags.
    this->reset();
    for (size_t index = 0; index < s_data.size(); ++index) {
      auto s = s_data[index];
      auto a = a_data[index];
      auto sp = sp_data[index];
      auto r = r_data[index];
      auto d = d_data[index];

      // update buffer
      this->update(s, a, sp, r, d);
    }
  }

  void printInfo() const {
    std::cout << "uniform replay buffer parameters:" << std::endl;
    std::cout << "max_size = " << max_size_ << std::endl;
    std::cout << "min_size = " << min_size_ << std::endl;
    std::cout << "n_envs = " << n_envs_ << std::endl;
  }

  torch::Device device() const { return device_; }

private:
  bool usesEligibilityCache() const {
    return skip_incomplete_steps_ && nstep_ > 1;
  }

  std::deque<std::vector<unsigned char>> terminal_batches_;
  std::deque<std::vector<size_t>> eligible_envs_;
  size_t eligible_count_ = 0;

  // the rbuffer contains tuples: (s, a, s', r, d)
  std::deque<BufferEntry> buffer_;
  // rng
  std::mt19937_64 rng_;
  // some parameters:
  float gamma_;
  int nstep_;
  RewardReductionMode reward_reduction_mode_;
  bool skip_incomplete_steps_;
};

} // namespace rl
} // namespace torchfort
