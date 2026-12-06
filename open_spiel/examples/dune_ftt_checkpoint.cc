#include "open_spiel/examples/dune_ftt_network.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

#include "open_spiel/examples/dune_sha256.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_ftt {

namespace {

int64_t ReadJsonInt(const json::Object& obj, const char* key,
                    int64_t default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsInt()) return it->second.GetInt();
  if (it->second.IsDouble()) return static_cast<int64_t>(it->second.GetDouble());
  return default_val;
}

double ReadJsonDouble(const json::Object& obj, const char* key,
                      double default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsDouble()) return it->second.GetDouble();
  if (it->second.IsInt()) return static_cast<double>(it->second.GetInt());
  return default_val;
}

bool ReadJsonBool(const json::Object& obj, const char* key, bool default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsBool()) return it->second.GetBool();
  if (it->second.IsString()) return it->second.GetString() == "true";
  return default_val;
}

std::string ReadJsonString(const json::Object& obj, const char* key,
                           const std::string& default_val) {
  auto it = obj.find(key);
  if (it == obj.end()) return default_val;
  if (it->second.IsString()) return it->second.GetString();
  return default_val;
}

}  // namespace

// ---------------------------------------------------------------------------
// Checkpoint IO
// ---------------------------------------------------------------------------
std::pair<std::string, std::string> ResolveFttCheckpointPaths(
    const std::string& path) {
  std::filesystem::path p(path);
  std::string ext = p.filename().extension().string();
  std::string base;
  if (ext == ".pt" || ext == ".json") {
    base = (p.parent_path() / p.stem()).string();
  } else {
    base = p.string();
  }
  return {base + ".pt", base + ".json"};
}

void SaveFttCheckpoint(
    const std::string& path,
    const std::shared_ptr<DuneFttActorImpl>& actor,
    const std::shared_ptr<DuneFttActorImpl>& ema_actor,
    const std::shared_ptr<DuneFttPrivilegedCriticImpl>& critic,
    const FttConfig& cfg,
    const json::Object& extra_metadata) {
  TORCH_CHECK(actor != nullptr, "SaveFttCheckpoint requires non-null actor");
  const auto [pt_path, json_path] = ResolveFttCheckpointPaths(path);
  std::filesystem::path parent = std::filesystem::path(pt_path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }

  const std::string pt_tmp = pt_path + ".tmp";
  {
    torch::serialize::OutputArchive archive;
    {
      torch::serialize::OutputArchive actor_arch;
      actor->save(actor_arch);
      archive.write("actor", actor_arch);
    }
    if (ema_actor) {
      torch::serialize::OutputArchive ema_arch;
      ema_actor->save(ema_arch);
      archive.write("ema_actor", ema_arch);
    }
    if (critic) {
      torch::serialize::OutputArchive critic_arch;
      critic->save(critic_arch);
      archive.write("critic", critic_arch);
    }
    archive.save_to(pt_tmp);
  }
  std::filesystem::rename(pt_tmp, pt_path);

  size_t pt_size = 0;
  const std::string sha256 = ComputeFileSHA256(pt_path, &pt_size);

  json::Object meta;
  meta["schema_version"] = cfg.schema_version;
  meta["d_model"] = cfg.d_model;
  meta["num_layers"] = cfg.num_layers;
  meta["num_heads"] = cfg.num_heads;
  meta["ffn_mult"] = cfg.ffn_mult;
  meta["entity_embed_dim"] = cfg.entity_embed_dim;
  meta["temporal_window"] = cfg.temporal_window;
  meta["num_fields"] = cfg.num_fields;
  meta["action_space"] = cfg.action_space;
  meta["logit_cap"] = static_cast<double>(cfg.logit_cap);
  meta["use_privileged_critic"] = cfg.use_privileged_critic;
  meta["enable_q_head"] = cfg.enable_q_head;
  meta["max_rope_len"] = cfg.max_rope_len;
  meta["categorical_value_bins"] = cfg.categorical_value_bins;
  if (cfg.categorical_value_bins >= 2) {
    meta["categorical_value_min"] =
        static_cast<double>(cfg.categorical_value_min);
    meta["categorical_value_max"] =
        static_cast<double>(cfg.categorical_value_max);
  }
  if (cfg.future_readout_dim > 0) {
    meta["future_readout_dim"] = cfg.future_readout_dim;
  }
  if (cfg.opponent_belief_dim > 0) {
    meta["opponent_belief_dim"] = cfg.opponent_belief_dim;
  }
  meta["has_ema_actor"] = static_cast<bool>(ema_actor != nullptr);
  meta["has_critic"] = static_cast<bool>(critic != nullptr);
  meta["model_sha256"] = sha256;
  meta["model_file_size"] = static_cast<int64_t>(pt_size);
  meta["pt_sha256"] = sha256;
  meta["pt_size_bytes"] = static_cast<int64_t>(pt_size);
  for (const auto& kv : extra_metadata) {
    meta[kv.first] = kv.second;
  }

  const std::string json_tmp = json_path + ".tmp";
  {
    std::ofstream ofs(json_tmp, std::ios::out | std::ios::trunc);
    if (!ofs) {
      SpielFatalError("SaveFttCheckpoint: failed to open " + json_tmp);
    }
    ofs << json::ToString(meta, /*wrap=*/true) << "\n";
    ofs.flush();
    if (!ofs) {
      SpielFatalError("SaveFttCheckpoint: failed to write " + json_tmp);
    }
  }
  std::filesystem::rename(json_tmp, json_path);
}

void LoadFttCheckpoint(
    const std::string& path,
    std::shared_ptr<DuneFttActorImpl>* actor,
    std::shared_ptr<DuneFttActorImpl>* ema_actor,
    std::shared_ptr<DuneFttPrivilegedCriticImpl>* critic,
    FttConfig* cfg,
    torch::Device device) {
  const auto [pt_path, json_path] = ResolveFttCheckpointPaths(path);
  if (!std::filesystem::exists(pt_path)) {
    SpielFatalError("LoadFttCheckpoint: missing weight archive " + pt_path);
  }
  if (!std::filesystem::exists(json_path)) {
    SpielFatalError("LoadFttCheckpoint: missing sidecar JSON " + json_path);
  }

  std::ifstream ifs(json_path);
  if (!ifs) {
    SpielFatalError("LoadFttCheckpoint: cannot open sidecar JSON " + json_path);
  }
  const std::string jstr((std::istreambuf_iterator<char>(ifs)),
                           std::istreambuf_iterator<char>());
  auto jval = json::FromString(jstr);
  if (!jval.has_value() || !jval->IsObject()) {
    SpielFatalError("LoadFttCheckpoint: malformed sidecar JSON " + json_path);
  }
  const auto& obj = jval->GetObject();

  std::string expected_sha = ReadJsonString(obj, "model_sha256", "");
  if (expected_sha.empty()) {
    expected_sha = ReadJsonString(obj, "pt_sha256", "");
  }
  if (!expected_sha.empty()) {
    const std::string actual_sha = ComputeFileSHA256(pt_path);
    if (actual_sha != expected_sha) {
      SpielFatalError("LoadFttCheckpoint: SHA-256 mismatch for " + pt_path +
                      " (expected " + expected_sha + ", got " + actual_sha +
                      ")");
    }
  }

  FttConfig loaded_cfg;
  loaded_cfg.schema_version =
      ReadJsonString(obj, "schema_version", loaded_cfg.schema_version);
  loaded_cfg.d_model = ReadJsonInt(obj, "d_model", loaded_cfg.d_model);
  loaded_cfg.num_layers = ReadJsonInt(obj, "num_layers", loaded_cfg.num_layers);
  loaded_cfg.num_heads = ReadJsonInt(obj, "num_heads", loaded_cfg.num_heads);
  loaded_cfg.ffn_mult = ReadJsonInt(obj, "ffn_mult", loaded_cfg.ffn_mult);
  loaded_cfg.entity_embed_dim =
      ReadJsonInt(obj, "entity_embed_dim", loaded_cfg.entity_embed_dim);
  loaded_cfg.temporal_window =
      ReadJsonInt(obj, "temporal_window", loaded_cfg.temporal_window);
  loaded_cfg.num_fields = ReadJsonInt(obj, "num_fields", loaded_cfg.num_fields);
  loaded_cfg.action_space =
      ReadJsonInt(obj, "action_space", loaded_cfg.action_space);
  loaded_cfg.logit_cap = static_cast<float>(
      ReadJsonDouble(obj, "logit_cap", loaded_cfg.logit_cap));
  loaded_cfg.use_privileged_critic = ReadJsonBool(
      obj, "use_privileged_critic", loaded_cfg.use_privileged_critic);
  loaded_cfg.enable_q_head =
      ReadJsonBool(obj, "enable_q_head", loaded_cfg.enable_q_head);
  loaded_cfg.max_rope_len =
      ReadJsonInt(obj, "max_rope_len", loaded_cfg.max_rope_len);
  loaded_cfg.categorical_value_bins = ReadJsonInt(
      obj, "categorical_value_bins", loaded_cfg.categorical_value_bins);
  loaded_cfg.categorical_value_min = static_cast<float>(ReadJsonDouble(
      obj, "categorical_value_min", loaded_cfg.categorical_value_min));
  loaded_cfg.categorical_value_max = static_cast<float>(ReadJsonDouble(
      obj, "categorical_value_max", loaded_cfg.categorical_value_max));
  loaded_cfg.future_readout_dim =
      ReadJsonInt(obj, "future_readout_dim", loaded_cfg.future_readout_dim);
  loaded_cfg.opponent_belief_dim =
      ReadJsonInt(obj, "opponent_belief_dim", loaded_cfg.opponent_belief_dim);
  if (cfg != nullptr) {
    *cfg = loaded_cfg;
  }

  torch::serialize::InputArchive archive;
  archive.load_from(pt_path, device);

  torch::NoGradGuard no_grad;
  if (actor != nullptr) {
    if (!*actor) {
      *actor = std::make_shared<DuneFttActorImpl>(loaded_cfg);
    }
    torch::serialize::InputArchive actor_arch;
    if (!archive.try_read("actor", actor_arch)) {
      SpielFatalError("LoadFttCheckpoint: missing 'actor' in " + pt_path);
    }
    (*actor)->load(actor_arch);
    (*actor)->to(device);
  }
  if (ema_actor != nullptr) {
    torch::serialize::InputArchive ema_arch;
    if (archive.try_read("ema_actor", ema_arch)) {
      if (!*ema_actor) {
        *ema_actor = std::make_shared<DuneFttActorImpl>(loaded_cfg);
      }
      (*ema_actor)->load(ema_arch);
      (*ema_actor)->to(device);
    }
  }
  if (critic != nullptr) {
    torch::serialize::InputArchive critic_arch;
    if (archive.try_read("critic", critic_arch)) {
      if (!*critic) {
        *critic = std::make_shared<DuneFttPrivilegedCriticImpl>(loaded_cfg);
      }
      (*critic)->load(critic_arch);
      (*critic)->to(device);
    }
  }
}

}  // namespace dune_ftt
}  // namespace open_spiel
