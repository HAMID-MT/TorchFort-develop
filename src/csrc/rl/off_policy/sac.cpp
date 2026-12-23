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

#include <algorithm>
#include <cmath>
#include <limits>
#include <torch/torch.h>

#include "internal/exceptions.h"
#include "internal/rl/distributions.h"
#include "internal/rl/off_policy/sac.h"

namespace torchfort {

namespace rl {

namespace off_policy {

void AlphaModel::setup(const float& alpha_value) {
  float alpha_val = alpha_value;
  alpha_coeff_ = true;
  if (alpha_val < 0.) {
    THROW_INVALID_USAGE("Invalid entropy coefficient alpha: has to be >= 0.");
  }

  if (alpha_val == 0.) {
    alpha_coeff_ = false;
    // make sure the log does not blow up, we check for alpha_coeff later
    alpha_val = 0.01;
  }
  log_alpha_ = register_parameter("log_alpha",
                                  torch::tensor({std::log(alpha_val)}, torch::TensorOptions().dtype(torch::kFloat32)));
}

// Implement the forward function.
torch::Tensor AlphaModel::forward(torch::Tensor input) {
  torch::Tensor output;
  if (alpha_coeff_) {
    output = torch::exp(log_alpha_) * input;
  } else {
    output = input * 0.;
  }
  return output;
}

torch::Tensor SACSystem::normalizeState(torch::Tensor state) const {
  if (!state_normalization_fixed_) {
    return state;
  }

  if (!state.defined() || state.dim() < 1) {
    THROW_INVALID_USAGE("Invalid state tensor for normalization.");
  }

  if (!state.is_floating_point()) {
    THROW_INVALID_USAGE("State normalization requires floating-point observations.");
  }

  if (state.size(-1) != state_mean_.numel()) {
    THROW_INVALID_USAGE(
        "Observation dimension does not match normalization statistics.");
  }

  if (state.device() != state_mean_fp32_device_.device()) {
    THROW_INVALID_USAGE("Unexpected device for state normalization.");
  }

  if (state.scalar_type() == torch::kFloat32) {
    return (state - state_mean_fp32_device_) / state_std_fp32_device_;
  }

  if (state.scalar_type() == torch::kFloat64) {
    return (state - state_mean_fp64_device_) / state_std_fp64_device_;
  }

  THROW_INVALID_USAGE("State normalization supports FP32 and FP64 observations.");
  return state;
}


// Fixed normalization is part of the network input contract.
void SACSystem::saveNormalizationMetadata(
    const std::string& checkpoint_dir) const {
  const auto path = std::filesystem::path(checkpoint_dir) /
                    "state_normalization.pt";

  if (!state_normalization_fixed_) {
    if (std::filesystem::exists(path)) {
      THROW_INVALID_USAGE(
          "Cannot overwrite a normalized checkpoint with raw observations.");
    }
    return;
  }

  torch::serialize::OutputArchive archive;
  archive.write("version", torch::tensor(
      {1}, torch::TensorOptions().dtype(torch::kInt64)));
  archive.write("mean", state_mean_);
  archive.write("std", state_std_);

  const auto temporary = path.string() + ".tmp";
  archive.save_to(temporary);
  std::filesystem::rename(temporary, path);
}

void SACSystem::checkNormalizationMetadata(
    const std::string& checkpoint_dir) const {
  const auto path = std::filesystem::path(checkpoint_dir) /
                    "state_normalization.pt";

  const bool exists = std::filesystem::exists(path);

  if (exists != state_normalization_fixed_) {
    THROW_INVALID_USAGE(
        "Checkpoint and configured state normalization modes differ.");
  }

  if (!exists) {
    return;
  }

  torch::serialize::InputArchive archive;
  archive.load_from(path.string(), torch::Device(torch::kCPU));

  torch::Tensor version, mean, stddev;
  archive.read("version", version);
  archive.read("mean", mean);
  archive.read("std", stddev);

  if (version.scalar_type() != torch::kInt64 ||
      version.dim() != 1 ||
      version.numel() != 1 ||
      version.item<int64_t>() != 1) {
    THROW_INVALID_USAGE(
        "Unsupported state normalization metadata version.");
  }

  if (mean.scalar_type() != torch::kFloat64 ||
      stddev.scalar_type() != torch::kFloat64 ||
      mean.dim() != 1 ||
      stddev.dim() != 1 ||
      mean.numel() != state_mean_.numel() ||
      stddev.numel() != state_std_.numel()) {
    THROW_INVALID_USAGE(
        "Invalid checkpoint normalization statistics.");
  }

  if (!torch::equal(mean, state_mean_) ||
      !torch::equal(stddev, state_std_)) {
    THROW_INVALID_USAGE(
        "Checkpoint normalization statistics do not match configuration.");
  }
}

void SACSystem::checkNormalizationComm(
    MPI_Comm mpi_comm) const {
  auto check_mpi = [](int status) {
    if (status != MPI_SUCCESS) {
      THROW_INVALID_USAGE(
          "MPI state normalization compatibility check failed.");
    }
  };

  const int local_mode = state_normalization_fixed_ ? 1 : 0;
  int min_mode = 0;
  int max_mode = 0;

  check_mpi(MPI_Allreduce(
      &local_mode, &min_mode, 1, MPI_INT, MPI_MIN, mpi_comm));

  check_mpi(MPI_Allreduce(
      &local_mode, &max_mode, 1, MPI_INT, MPI_MAX, mpi_comm));

  if (min_mode != max_mode) {
    THROW_INVALID_USAGE(
        "State normalization mode differs across MPI ranks.");
  }

  if (!state_normalization_fixed_) {
    return;
  }

  const long long local_dim = state_mean_.numel();
  long long min_dim = 0;
  long long max_dim = 0;

  check_mpi(MPI_Allreduce(
      &local_dim, &min_dim, 1,
      MPI_LONG_LONG_INT, MPI_MIN, mpi_comm));

  check_mpi(MPI_Allreduce(
      &local_dim, &max_dim, 1,
      MPI_LONG_LONG_INT, MPI_MAX, mpi_comm));

  if (min_dim != max_dim || min_dim <= 0 ||
      max_dim > std::numeric_limits<int>::max()) {
    THROW_INVALID_USAGE(
        "State normalization dimension differs across MPI ranks.");
  }

  const int count = static_cast<int>(local_dim);

  auto reference_mean = state_mean_.clone().contiguous();
  auto reference_std = state_std_.clone().contiguous();

  check_mpi(MPI_Bcast(
      reference_mean.data_ptr<double>(),
      count, MPI_DOUBLE, 0, mpi_comm));

  check_mpi(MPI_Bcast(
      reference_std.data_ptr<double>(),
      count, MPI_DOUBLE, 0, mpi_comm));

  const int local_mismatch =
      (!torch::equal(reference_mean, state_mean_) ||
       !torch::equal(reference_std, state_std_)) ? 1 : 0;

  int global_mismatch = 0;

  check_mpi(MPI_Allreduce(
      &local_mismatch, &global_mismatch,
      1, MPI_INT, MPI_MAX, mpi_comm));

  if (global_mismatch != 0) {
    THROW_INVALID_USAGE(
        "State normalization statistics differ across MPI ranks.");
  }
}

SACSystem::SACSystem(const char* name, const YAML::Node& system_node, int model_device, int rb_device)
    : RLOffPolicySystem(model_device, rb_device) {

  // get basic parameters first
  auto algo_node = system_node["algorithm"];
  if (algo_node["parameters"]) {
    auto params = get_params(algo_node["parameters"]);
    std::set<std::string> supported_params{"batch_size", "num_critics", "nstep", "nstep_reward_reduction",
                                           "gamma",      "rho",         "alpha", "target_entropy", "actor_sampling_mode",
                                           "state_normalization", "state_mean", "state_std"};
    check_params(supported_params, params.keys());
    // Fixed statistical preprocessing of raw observations.
    const auto normalization_mode =
        params.get_param<std::string>("state_normalization", "none");

    if (normalization_mode.size() != 1) {
      THROW_INVALID_USAGE("state_normalization requires exactly one value.");
    }

    const auto normalization_keys = params.keys();
    const bool has_mean = normalization_keys.count("state_mean") != 0;
    const bool has_std = normalization_keys.count("state_std") != 0;

    if (normalization_mode[0] == "none") {
      if (has_mean || has_std) {
        THROW_INVALID_USAGE(
            "state_mean and state_std require fixed normalization.");
      }
    } else if (normalization_mode[0] == "fixed") {
      if (!has_mean || !has_std) {
        THROW_INVALID_USAGE(
            "Fixed normalization requires state_mean and state_std.");
      }

      auto parse_statistics = [&](const std::string& key) {
        std::vector<double> values;
        for (const auto& entry : params.get_param<std::string>(key)) {
          std::size_t consumed = 0;
          double value = 0.0;
          try {
            value = std::stod(entry, &consumed);
          } catch (const std::exception&) {
            THROW_INVALID_USAGE("Invalid numerical value in " + key);
          }
          if (consumed != entry.size() || !std::isfinite(value)) {
            THROW_INVALID_USAGE("Invalid finite numerical value in " + key);
          }
          values.push_back(value);
        }
        if (values.empty()) {
          THROW_INVALID_USAGE("Empty normalization parameter: " + key);
        }
        return values;
      };

      const auto mean = parse_statistics("state_mean");
      const auto stddev = parse_statistics("state_std");

      if (mean.size() != stddev.size()) {
        THROW_INVALID_USAGE(
            "state_mean and state_std must have equal lengths.");
      }

      for (const auto value : stddev) {
        if (value <= 0.0) {
          THROW_INVALID_USAGE("state_std must be strictly positive.");
        }
      }

      const auto options = torch::TensorOptions().dtype(torch::kFloat64);
      state_mean_ = torch::tensor(mean, options);
      state_std_ = torch::tensor(stddev, options);
      // Prepare device-local statistics once.
      const auto mean_fp32 = state_mean_.to(torch::kFloat32);
      const auto std_fp32 = state_std_.to(torch::kFloat32);

      if (!torch::isfinite(mean_fp32).all().item<bool>() ||
          !torch::isfinite(std_fp32).all().item<bool>() ||
          !(std_fp32 > 0).all().item<bool>()) {
        THROW_INVALID_USAGE(
            "Normalization statistics are not representable in FP32.");
      }

      state_mean_fp32_device_ = mean_fp32.to(model_device_);
      state_std_fp32_device_ = std_fp32.to(model_device_);
      state_mean_fp64_device_ = state_mean_.to(model_device_);
      state_std_fp64_device_ = state_std_.to(model_device_);

      state_normalization_fixed_ = true;
    } else {
      THROW_INVALID_USAGE("state_normalization must be none or fixed.");
    }

    // Preserve historical SAC sampling unless explicitly enabled.
    const auto actor_sampling_mode =
        params.get_param<std::string>("actor_sampling_mode", "single")[0];

    if (actor_sampling_mode == "single") {
      actor_antithetic_ = false;
    } else if (actor_sampling_mode == "anti2") {
      actor_antithetic_ = true;
    } else {
      THROW_INVALID_USAGE(
          "actor_sampling_mode must be single or anti2.");
    }

    batch_size_ = params.get_param<int>("batch_size")[0];
    num_critics_ = params.get_param<int>("num_critics", 2)[0];
    gamma_ = params.get_param<float>("gamma")[0];
    rho_ = params.get_param<float>("rho")[0];
    // alpha needs special care
    AlphaModel am;
    am.setup(params.get_param<float>("alpha", 0.)[0]);
    alpha_model_ = std::make_shared<AlphaModel>(am);
    alpha_model_->to(model_device_);
    // remaining parameters
    target_entropy_ = params.get_param<float>("target_entropy_", 1.)[0];
    nstep_ = params.get_param<int>("nstep", 1)[0];
    auto redmode = params.get_param<std::string>("nstep_reward_reduction", "sum")[0];
    if (redmode == "sum") {
      nstep_reward_reduction_ = RewardReductionMode::Sum;
    } else if (redmode == "mean") {
      nstep_reward_reduction_ = RewardReductionMode::Mean;
    } else if (redmode == "weighted_mean") {
      nstep_reward_reduction_ = RewardReductionMode::WeightedMean;
    } else {
      std::invalid_argument("Unknown nstep_reward_reduction specified");
    }
  } else {
    THROW_INVALID_USAGE("Missing parameters section in algorithm section in configuration file.");
  }

  if (system_node["actor"]) {
    auto actor_node = system_node["actor"];
    std::string noise_actor_type = sanitize(actor_node["type"].as<std::string>());
    if (actor_node["parameters"]) {
      auto params = get_params(actor_node["parameters"]);
      std::set<std::string> supported_params{"a_low", "a_high"};
      check_params(supported_params, params.keys());
      a_low_ = params.get_param<float>("a_low")[0];
      a_high_ = params.get_param<float>("a_high")[0];
    } else {
      THROW_INVALID_USAGE("Missing parameters section in actor section in configuration file.");
    }
  } else {
    THROW_INVALID_USAGE("Missing actor section in configuration file.");
  }

  if (system_node["replay_buffer"]) {
    auto rb_node = system_node["replay_buffer"];
    std::string rb_type = sanitize(rb_node["type"].as<std::string>());
    if (rb_node["parameters"]) {
      // Validate the optional seed before generic YAML conversion.
      bool has_replay_seed = false;
      unsigned int replay_seed = 0u;

      for (const auto& entry : rb_node["parameters"]) {
        if (sanitize(entry.first.as<std::string>()) != "seed") {
          continue;
        }

        if (has_replay_seed) {
          THROW_INVALID_USAGE("Duplicate replay seed parameter.");
        }
        has_replay_seed = true;

        const auto node = entry.second;
        std::string text;

        if (node.IsScalar()) {
          text = node.Scalar();
        } else if (node.IsSequence() && node.size() == 1 &&
                   node[0].IsScalar()) {
          text = node[0].Scalar();
        } else {
          THROW_INVALID_USAGE(
              "Replay seed requires one nonnegative integer.");
        }

        if (text.empty() ||
            text.find_first_not_of("0123456789") != std::string::npos) {
          THROW_INVALID_USAGE(
              "Replay seed requires decimal digits only.");
        }

        int value = 0;
        std::size_t consumed = 0;
        try {
          value = std::stoi(text, &consumed, 10);
        } catch (const std::exception&) {
          THROW_INVALID_USAGE("Replay seed is outside the integer range.");
        }

        if (consumed != text.size() || value < 0) {
          THROW_INVALID_USAGE("Invalid replay seed.");
        }

        replay_seed = static_cast<unsigned int>(value);
      }

      auto params = get_params(rb_node["parameters"]);
      std::set<std::string> supported_params{"type", "max_size", "min_size", "n_envs", "seed"};
      check_params(supported_params, params.keys());
      auto max_size = static_cast<size_t>(params.get_param<int>("max_size")[0]);
      auto min_size = static_cast<size_t>(params.get_param<int>("min_size")[0]);
      auto n_envs = static_cast<size_t>(params.get_param<int>("n_envs", 1)[0]);

      // distinction between buffer types
      if (rb_type == "uniform") {
        replay_buffer_ = std::make_shared<UniformReplayBuffer>(max_size, min_size, n_envs, gamma_, nstep_,
                                                               nstep_reward_reduction_, rb_device);

        // Optional centralized replay RNG initialization.
        // Omission preserves the historical default RNG state.
        if (has_replay_seed) {
          replay_buffer_->setSeed(replay_seed);
        }
      } else {
        THROW_INVALID_USAGE(rb_type);
      }
    } else {
      THROW_INVALID_USAGE("Missing parameters section in replay_buffer section in configuration file.");
    }
  } else {
    THROW_INVALID_USAGE("Missing replay_buffer section in configuration file.");
  }

  // general section
  // resize critics vector
  q_models_.resize(num_critics_);
  q_models_target_.resize(num_critics_);

  // get value model hook
  if (system_node["critic_model"]) {
    for (int i = 0; i < q_models_.size(); ++i) {
      q_models_[i].model = get_model(system_node["critic_model"]);
      q_models_[i].model->to(model_device_);
      q_models_target_[i].model = get_model(system_node["critic_model"]);
      q_models_target_[i].model->to(model_device_);
      // change weights for models
      init_parameters(q_models_[i].model);
      // copy new parameters
      copy_parameters(q_models_target_[i].model, q_models_[i].model);
      // freeze weights for target
      set_grad_state(q_models_target_[i].model, false);
      // set state
      std::string qname = "critic_" + std::to_string(i);
      q_models_[i].state = get_state(qname.c_str(), system_node);
      qname = "critic_target_" + std::to_string(i);
      q_models_target_[i].state = get_state(qname.c_str(), system_node);
    }
  } else {
    THROW_INVALID_USAGE("Missing critic_model block in configuration file.");
  }

  // get policy model hooks
  std::shared_ptr<ModelWrapper> p_model;
  if (system_node["policy_model"]) {
    auto policy_node = system_node["policy_model"];

    // get basic policy parameters:
    p_model = get_model(policy_node);
    p_model->to(model_device_);
  } else {
    THROW_INVALID_USAGE("Missing policy_model block in configuration file.");
  }
  // SAC policies should always be squashed
  p_model_.model = std::make_shared<GaussianPolicy>(std::move(p_model), /* squashed = */ true);
  p_model_.state = get_state("actor", system_node);

  // get optimizers
  if (system_node["optimizer"]) {
    // policy model
    p_model_.optimizer = get_optimizer(system_node["optimizer"], p_model_.model->parameters());
    // value model
    for (auto& q_model : q_models_) {
      q_model.optimizer = get_optimizer(system_node["optimizer"], q_model.model);
    }
  } else {
    THROW_INVALID_USAGE("Missing optimizer block in configuration file.");
  }

  // in this case we want to optimize the entropy coefficient
  if (system_node["alpha_optimizer"]) {
    // register alpha as a new parameter
    alpha_optimizer_ = get_optimizer(system_node["alpha_optimizer"], alpha_model_->parameters());
  } else {
    alpha_optimizer_ = nullptr;
  }

  // get schedulers
  // policy model
  if (system_node["policy_lr_scheduler"]) {
    p_model_.lr_scheduler = get_lr_scheduler(system_node["policy_lr_scheduler"], p_model_.optimizer);
  } else {
    THROW_INVALID_USAGE("Missing policy_lr_scheduler block in configuration file.");
  }
  // critic models
  if (system_node["critic_lr_scheduler"]) {
    for (auto& q_model : q_models_) {
      q_model.lr_scheduler = get_lr_scheduler(system_node["critic_lr_scheduler"], q_model.optimizer);
    }
  } else {
    THROW_INVALID_USAGE("Missing critic_lr_scheduler block in configuration file.");
  }

  // alpha parameter
  if (system_node["alpha_lr_scheduler"] && alpha_optimizer_) {
    alpha_lr_scheduler_ = get_lr_scheduler(system_node["alpha_lr_scheduler"], alpha_optimizer_);
  } else {
    alpha_lr_scheduler_ = nullptr;
  }

  // Setting up general options
  system_state_ = get_state(name, system_node);

  // print settings if requested
  if (system_state_->verbose) {
    printInfo();
  }
}

void SACSystem::printInfo() const {
  std::cout << "SAC parameters:" << std::endl;
  std::cout << "batch_size = " << batch_size_ << std::endl;
  std::cout << "num_critics = " << num_critics_ << std::endl;
  std::cout << "nstep = " << nstep_ << std::endl;
  std::cout << "reward_nstep_mode = " << nstep_reward_reduction_ << std::endl;
  std::cout << "gamma = " << gamma_ << std::endl;
  std::cout << "rho = " << rho_ << std::endl;
  if (alpha_model_->alpha_coeff_) {
    std::cout << "alpha = " << torch::exp(alpha_model_->log_alpha_).item<float>() << std::endl;
  } else {
    std::cout << "alpha = " << 0. << std::endl;
  }
  if (alpha_optimizer_) {
    std::cout << "learnable alpha = " << true << std::endl;
  } else {
    std::cout << "learnable alpha = " << false << std::endl;
  }
  std::cout << "a_low = " << a_low_ << std::endl;
  std::cout << "a_high = " << a_high_ << std::endl;
  std::cout << std::endl;
  std::cout << "replay buffer:" << std::endl;
  replay_buffer_->printInfo();
  return;
}

torch::Device SACSystem::modelDevice() const { return model_device_; }

torch::Device SACSystem::rbDevice() const { return rb_device_; }

int SACSystem::getRank() const {
  if (!system_comm_) {
    return 0;
  } else {
    return system_comm_->rank;
  }
}

void SACSystem::initSystemComm(MPI_Comm mpi_comm) {
  checkNormalizationComm(mpi_comm);

  // Set up distributed communicators for all models
  // system
  system_comm_ = std::make_shared<Comm>(mpi_comm);
  system_comm_->initialize(model_device_.is_cuda());
  // policy
  p_model_.comm = std::make_shared<Comm>(mpi_comm);
  p_model_.comm->initialize(model_device_.is_cuda());
  // critic
  for (auto& q_model : q_models_) {
    q_model.comm = std::make_shared<Comm>(mpi_comm);
    q_model.comm->initialize(model_device_.is_cuda());
  }
  for (auto& q_model_target : q_models_target_) {
    q_model_target.comm = std::make_shared<Comm>(mpi_comm);
    q_model_target.comm->initialize(model_device_.is_cuda());
  }
  // we do not need an alpha comm objects since p-model comm is used for that

  // move to device before broadcasting
  // policy
  p_model_.model->to(model_device_);
  // critic
  for (auto& q_model : q_models_) {
    q_model.model->to(model_device_);
  }
  for (auto& q_model_target : q_models_target_) {
    q_model_target.model->to(model_device_);
  }
  // alpha
  alpha_model_->to(model_device_);

  // Broadcast initial model parameters from rank 0
  // policy
  for (auto& p : p_model_.model->parameters()) {
    p_model_.comm->broadcast(p, 0);
  }
  // critic
  for (auto& q_model : q_models_) {
    for (auto& p : q_model.model->parameters()) {
      q_model.comm->broadcast(p, 0);
    }
  }
  for (auto& q_model_target : q_models_target_) {
    for (auto& p : q_model_target.model->parameters()) {
      q_model_target.comm->broadcast(p, 0);
    }
  }
  // alpha
  for (auto& p : alpha_model_->parameters()) {
    p_model_.comm->broadcast(p, 0);
  }

  return;
}

// Save checkpoint
void SACSystem::saveCheckpoint(const std::string& checkpoint_dir) const {
  using namespace torchfort;
  std::filesystem::path root_dir(checkpoint_dir);

  const auto normalization_path =
      root_dir / "state_normalization.pt";

  if (std::filesystem::exists(normalization_path)) {
    checkNormalizationMetadata(checkpoint_dir);
  } else if (state_normalization_fixed_ &&
             std::filesystem::exists(
                 root_dir / "policy" / "model.pt")) {
    THROW_INVALID_USAGE(
        "Cannot overwrite a raw checkpoint with normalized observations.");
  }


  if (!std::filesystem::exists(root_dir)) {
    bool rv = std::filesystem::create_directory(root_dir);
    if (!rv) {
      THROW_INVALID_USAGE("Could not create checkpoint directory " + root_dir.native() + ".");
    }
  }

  saveNormalizationMetadata(checkpoint_dir);

  // policy
  {
    std::filesystem::path policy_root_dir = root_dir / "policy";
    if (!std::filesystem::exists(policy_root_dir)) {
      bool rv = std::filesystem::create_directory(policy_root_dir);
      if (!rv) {
        THROW_INVALID_USAGE("Could not create policy checkpoint directory " + policy_root_dir.native() + ".");
      }
    }
    auto model_path = policy_root_dir / "model.pt";
    p_model_.model->save(model_path.native());

    auto optimizer_path = policy_root_dir / "optimizer.pt";
    torch::save(*p_model_.optimizer, optimizer_path.native());

    auto lr_path = policy_root_dir / "lr.pt";
    p_model_.lr_scheduler->save(lr_path.native());

    auto state_path = policy_root_dir / "state.pt";
    p_model_.state->save(state_path.native());
  }

  // critic
  for (int i = 0; i < q_models_.size(); ++i) {
    auto q_model = q_models_[i];
    std::string subdir = "critic_" + std::to_string(i);
    save_model_pack(q_model, root_dir / subdir, true);
  }

  // critic target
  for (int i = 0; i < q_models_target_.size(); ++i) {
    auto q_model_target = q_models_target_[i];
    std::string subdir = "critic_target_" + std::to_string(i);
    save_model_pack(q_model_target, root_dir / subdir, false);
  }

  // alpha
  if (alpha_optimizer_) {

    std::filesystem::path alpha_root_dir = root_dir / "alpha";
    if (!std::filesystem::exists(alpha_root_dir)) {
      bool rv = std::filesystem::create_directory(alpha_root_dir);
      if (!rv) {
        THROW_INVALID_USAGE("Could not create alpha checkpoint directory " + alpha_root_dir.native() + ".");
      }
    }

    auto model_path = alpha_root_dir / "model.pt";
    alpha_model_->to(torch::Device(torch::kCPU));
    torch::save(alpha_model_, model_path.native());
    alpha_model_->to(model_device_);

    auto optimizer_path = alpha_root_dir / "optimizer.pt";
    torch::save(*alpha_optimizer_, optimizer_path.native());

    if (alpha_lr_scheduler_) {
      auto lr_path = alpha_root_dir / "lr.pt";
      alpha_lr_scheduler_->save(lr_path.native());
    }
  }

  // system state
  {
    auto state_path = root_dir / "state.pt";
    system_state_->save(state_path.native());
  }

  // lastly, save the replay buffer:
  {
    auto buffer_path = root_dir / "replay_buffer";
    replay_buffer_->save(buffer_path);
  }
}

void SACSystem::loadCheckpoint(const std::string& checkpoint_dir) {
  using namespace torchfort;
  std::filesystem::path root_dir(checkpoint_dir);

  checkNormalizationMetadata(checkpoint_dir);

  // policy
  {
    auto model_path = root_dir / "policy" / "model.pt";
    if (!std::filesystem::exists(model_path)) {
      THROW_INVALID_USAGE("Could not find " + model_path.native() + ".");
    }
    p_model_.model->load(model_path.native());

    // connect model and optimizer parameters:
    p_model_.optimizer->parameters() = p_model_.model->parameters();

    auto optimizer_path = root_dir / "policy" / "optimizer.pt";
    if (!std::filesystem::exists(optimizer_path)) {
      THROW_INVALID_USAGE("Could not find " + optimizer_path.native() + ".");
    }
    torch::load(*(p_model_.optimizer), optimizer_path.native());

    auto lr_path = root_dir / "policy" / "lr.pt";
    if (!std::filesystem::exists(lr_path)) {
      THROW_INVALID_USAGE("Could not find " + lr_path.native() + ".");
    }
    p_model_.lr_scheduler->load(lr_path.native(), *(p_model_.optimizer));

    auto state_path = root_dir / "policy" / "state.pt";
    if (!std::filesystem::exists(state_path)) {
      THROW_INVALID_USAGE("Could not find " + state_path.native() + ".");
    }
    p_model_.state->load(state_path.native());
  }

  // critic
  for (int i = 0; i < q_models_.size(); ++i) {
    auto q_model = q_models_[i];
    std::string subdir = "critic_" + std::to_string(i);
    load_model_pack(q_model, root_dir / subdir, true);
  }

  // critic target
  for (int i = 0; i < q_models_target_.size(); ++i) {
    auto q_model_target = q_models_target_[i];
    std::string subdir = "critic_target_" + std::to_string(i);
    load_model_pack(q_model_target, root_dir / subdir, false);
  }

  // alpha
  if (alpha_optimizer_) {
    auto model_path = root_dir / "alpha" / "model.pt";
    if (!std::filesystem::exists(model_path)) {
      THROW_INVALID_USAGE("Could not find " + model_path.native() + ".");
    }
    alpha_model_->to(torch::Device(torch::kCPU));
    torch::load(alpha_model_, model_path.native());
    alpha_model_->to(model_device_);

    // connect model and optimizer parameters:
    alpha_optimizer_->parameters() = alpha_model_->parameters();

    auto optimizer_path = root_dir / "alpha" / "optimizer.pt";
    if (!std::filesystem::exists(optimizer_path)) {
      THROW_INVALID_USAGE("Could not find " + optimizer_path.native() + ".");
    }
    torch::load(*(alpha_optimizer_), optimizer_path.native());

    if (alpha_lr_scheduler_) {
      auto lr_path = root_dir / "alpha" / "lr.pt";
      if (!std::filesystem::exists(lr_path)) {
        THROW_INVALID_USAGE("Could not find " + lr_path.native() + ".");
      }
      alpha_lr_scheduler_->load(lr_path.native(), *(alpha_optimizer_));
    }
  }

  // system state
  {
    auto state_path = root_dir / "state.pt";
    if (!std::filesystem::exists(state_path)) {
      THROW_INVALID_USAGE("Could not find " + state_path.native() + ".");
    }
    system_state_->load(state_path.native());
  }

  // lastly, load the replay buffer:
  {
    auto buffer_path = root_dir / "replay_buffer";
    if (!std::filesystem::exists(buffer_path)) {
      THROW_INVALID_USAGE("Could not find " + buffer_path.native() + ".");
    }
    replay_buffer_->load(buffer_path);
  }
}

// Inference-only model loading. Unlike loadCheckpoint(), this reads only
// model archives with explicit CPU/GPU device mapping supplied by ModelWrapper.
// GPU-serialized optimizer, replay buffer, entropy temperature and counters
// are deliberately NOT restored. Suitable for frozen policy prediction, not
// for resuming SAC training.
//
// Fixed state normalization metadata is checked before loading weights.
// The caller must still verify architecture/action bounds and compare
// identical feature vectors before claiming CPU/GPU policy equivalence.
void SACSystem::loadModel(const std::string& checkpoint_dir) {
  std::filesystem::path root_dir(checkpoint_dir);

  checkNormalizationMetadata(checkpoint_dir);

  auto load_weights = [](auto& pack, const std::filesystem::path& directory) {
    auto model_path = directory / "model.pt";
    if (!std::filesystem::exists(model_path)) {
      THROW_INVALID_USAGE("Could not find " + model_path.native() + ".");
    }
    // ModelWrapper::load maps model tensors onto pack.model->device()
    // (CPU when model_device=-1), even if saved on a CUDA device.
    pack.model->load(model_path.native());
    if (pack.optimizer) {
      pack.optimizer->parameters() = pack.model->parameters();
    }
  };

  load_weights(p_model_, root_dir / "policy");
  for (int i = 0; i < q_models_.size(); ++i) {
    load_weights(q_models_[i], root_dir / ("critic_" + std::to_string(i)));
  }

  // Synchronize target critics from restored online critics. No optimizer
  // state or replay transition is needed for deterministic policy prediction.
  for (int i = 0; i < q_models_target_.size(); ++i) {
    copy_parameters(q_models_target_[i].model, q_models_[i].model);
  }
}

// we should pass a tuple (s, a, s', r, d)
void SACSystem::updateReplayBuffer(torch::Tensor s, torch::Tensor a, torch::Tensor sp, torch::Tensor r,
                                   torch::Tensor d) {
  // Rescale the physical environment action
  // [a_low, a_high] -> [-1, 1] before storing it.
  // SAC critics and the squashed Gaussian policy operate in
  // this normalized action coordinate system.
  auto scaled_action = scale_action(a, a_low_, a_high_);
  replay_buffer_->update(s, scaled_action, sp, r, d);
}

void SACSystem::updateReplayBuffer(torch::Tensor s, torch::Tensor a, torch::Tensor sp, float r, bool d) {
  auto options = torch::TensorOptions().dtype(torch::kFloat32).device(rb_device_);
  torch::Tensor stensu = torch::unsqueeze(s, 0);
  torch::Tensor atensu = torch::unsqueeze(a, 0);
  torch::Tensor sptensu = torch::unsqueeze(sp, 0);
  torch::Tensor rtensu = torch::tensor({r}, options);
  torch::Tensor dtensu = torch::tensor({d ? 1. : 0.}, options);

  SACSystem::updateReplayBuffer(stensu, atensu, sptensu, rtensu, dtensu);
}

void SACSystem::setSeed(unsigned int seed) { replay_buffer_->setSeed(seed); }

bool SACSystem::isReady() { return (replay_buffer_->isReady()); }

std::shared_ptr<ModelState> SACSystem::getSystemState_() { return system_state_; }

std::shared_ptr<Comm> SACSystem::getSystemComm_() { return system_comm_; }

// do exploration step without knowledge about the state
// for example, apply random action
torch::Tensor SACSystem::explore(torch::Tensor action) {
  // no grad guard
  torch::NoGradGuard no_grad;

  // create new empty tensor:
  auto result = torch::empty_like(action).uniform_(a_low_, a_high_);

  return result;
}

torch::Tensor SACSystem::predict(torch::Tensor state) {
  // no grad guard
  torch::NoGradGuard no_grad;

  // prepare inputs
  p_model_.model->to(model_device_);
  p_model_.model->eval();
  state = state.to(model_device_);
  state = normalizeState(state);

  // do fwd pass
  auto action = (p_model_.model)->forwardDeterministic(state);

  // clip action
  action = unscale_action(action, a_low_, a_high_);

  return action;
}

torch::Tensor SACSystem::predictExplore(torch::Tensor state) {
  // no grad guard
  torch::NoGradGuard no_grad;

  // prepare inputs
  p_model_.model->to(model_device_);
  p_model_.model->eval();
  state = state.to(model_device_);
  state = normalizeState(state);

  // do fwd pass
  torch::Tensor action, log_probs;
  std::tie(action, log_probs) = (p_model_.model)->forwardNoise(state);

  // clip action
  action = unscale_action(action, a_low_, a_high_);

  return action;
}

torch::Tensor SACSystem::evaluate(torch::Tensor state, torch::Tensor action) {
  // no grad guard
  torch::NoGradGuard no_grad;

  // prepare inputs
  q_models_target_[0].model->to(model_device_);
  q_models_target_[0].model->eval();
  state = state.to(model_device_);
  state = normalizeState(state);
  action = action.to(model_device_);

  // do fwd pass
  torch::Tensor reward = (q_models_target_[0].model)->forward(std::vector<torch::Tensor>{state, action})[0];

  // squeeze
  reward = torch::squeeze(reward, 1);

  return reward;
}

void SACSystem::trainStep(float& p_loss_val, float& q_loss_val) {
  // increment train step counter first, this avoids an initial policy update at start
  train_step_count_++;

  // we need these
  torch::Tensor s, a, ap, sp, r, d;
  {
    torch::NoGradGuard no_grad;

    // get a sample from the replay buffer
    std::tie(s, a, sp, r, d) = replay_buffer_->sample(batch_size_);

    // upload to device
    s = s.to(model_device_);
    a = a.to(model_device_);
    sp = sp.to(model_device_);
    r = r.to(model_device_);
    d = d.to(model_device_);

    // Normalize sampled observations without modifying raw replay storage.
    s = normalizeState(s);
    sp = normalizeState(sp);
  }

  // train step
  train_sac(p_model_, q_models_, q_models_target_, s, sp, a, r, d, alpha_model_, alpha_optimizer_, alpha_lr_scheduler_,
            target_entropy_, static_cast<float>(std::pow(gamma_, nstep_)), rho_, p_loss_val, q_loss_val, actor_antithetic_);
}

} // namespace off_policy

} // namespace rl

} // namespace torchfort
