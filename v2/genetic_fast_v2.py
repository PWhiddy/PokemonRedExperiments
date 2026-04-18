import json
import os
import sys
import time
import traceback
import faulthandler  # <-- Added for C-level crash detection
from os.path import exists
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, vmap
from torch.utils.tensorboard import SummaryWriter

from red_gym_env_v2 import RedGymEnv
from stream_agent_wrapper import StreamWrapper
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv


def make_env(rank, env_conf, seed=0):
    """
    Utility function for multiprocessed env.
    :param seed: (int) the initial seed for RNG
    :param rank: (int) index of the subprocess
    """

    def _init():
        # Enable C-level crash tracebacks for this specific worker
        faulthandler.enable() 
        
        env = StreamWrapper(
            RedGymEnv(env_conf),
            stream_metadata={
                "user": "pw-genetic",
                "env_id": rank,
                "color": "#cc5522",
                "extra": "",
            },
        )
        env.reset(seed=(seed + rank))
        return env

    set_random_seed(seed)
    return _init


class GeneticPolicy(nn.Module):
    def __init__(self, action_count, event_dim, recent_action_dim):
        super().__init__()
        self.screen_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.map_encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.event_encoder = nn.Sequential(
            nn.Linear(event_dim, 128),
            nn.ReLU(),
        )
        self.recent_action_embedding = nn.Embedding(action_count, recent_action_dim)
        self.misc_encoder = nn.Sequential(
            nn.Linear(1 + 8 + 8 + 3 * recent_action_dim, 64),
            nn.ReLU(),
        )

        with torch.no_grad():
            screen_dim = self.screen_encoder(torch.zeros(1, 3, 72, 80)).shape[1]
            map_dim = self.map_encoder(torch.zeros(1, 1, 48, 48)).shape[1]

        trunk_input_dim = screen_dim + map_dim + 128 + 64
        self.policy_head = nn.Sequential(
            nn.Linear(trunk_input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, action_count),
        )

    def forward(self, obs):
        screens = obs["screens"].float().permute(0, 3, 1, 2) / 255.0
        explore_map = obs["map"].float().permute(0, 3, 1, 2) / 255.0
        events = obs["events"].float()

        recent_actions = obs["recent_actions"].long()
        recent_action_features = self.recent_action_embedding(recent_actions).reshape(
            recent_actions.shape[0], -1
        )

        misc = torch.cat(
            [
                obs["health"].float(),
                obs["level"].float(),
                obs["badges"].float(),
                recent_action_features,
            ],
            dim=1,
        )

        features = torch.cat(
            [
                self.screen_encoder(screens),
                self.map_encoder(explore_map),
                self.event_encoder(events),
                self.misc_encoder(misc),
            ],
            dim=1,
        )
        return self.policy_head(features)


def obs_to_torch(obs, device):
    return {key: torch.as_tensor(value, device=device) for key, value in obs.items()}


def flatten_parameters(model):
    return np.concatenate(
        [param.detach().cpu().numpy().ravel() for param in model.parameters()]
    ).astype(np.float32)


def load_flat_parameters(model, flat_params):
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            size = param.numel()
            values = flat_params[offset : offset + size].reshape(param.shape)
            tensor = torch.from_numpy(values).to(device=param.device, dtype=param.dtype)
            param.copy_(tensor)
            offset += size


def one_policy_forward(policy, params, obs):
    single_obs = {key: value.unsqueeze(0) for key, value in obs.items()}
    return functional_call(policy, params, (single_obs,)).squeeze(0)


class GeneticTrainer:
    def __init__(
        self,
        env_maker,
        env,
        policy,
        session_path,
        population_size,
        elite_count,
        mutation_std,
        mutation_decay,
        min_mutation_std,
        seed,
        device,
    ):
        self.env_maker = env_maker
        self.env = env
        self.policy = policy
        self.session_path = session_path
        self.population_size = population_size
        self.elite_count = elite_count
        self.mutation_std = mutation_std
        self.mutation_decay = mutation_decay
        self.min_mutation_std = min_mutation_std
        self.rng = np.random.default_rng(seed)
        self.device = device
        self.num_envs = env.num_envs
        self.base_genome = flatten_parameters(policy)
        self.genome_dim = self.base_genome.size
        self.writer = SummaryWriter(log_dir=session_path)
        self.total_env_steps = 0
        self.log_interval_seconds = 1200.0
        self.last_speed_log_time = time.monotonic()
        self.last_speed_log_steps = 0
        self.parameter_specs = [
            (name, tuple(param.shape), param.numel())
            for name, param in self.policy.named_parameters()
        ]
        self.vectorized_policy = vmap(
            lambda params, obs: one_policy_forward(self.policy, params, obs),
            in_dims=(0, 0),
        )
        #if hasattr(torch, "compile"):
        #    self.vectorized_policy = torch.compile(self.vectorized_policy, mode="max-autotune")
        if self.population_size != self.num_envs:
            raise ValueError(
                f"population_size ({self.population_size}) must match num_envs ({self.num_envs})"
            )

    def initialize_population(self, init_noise_std):
        noise = self.rng.normal(
            0.0,
            init_noise_std,
            size=(self.population_size, self.genome_dim),
        ).astype(np.float32)
        return self.base_genome[None, :] + noise

    def act_for_batch(self, obs, params):
        obs_torch = obs_to_torch(obs, self.device)
        with torch.inference_mode():
            logits = self.vectorized_policy(params, obs_torch)
        
        return np.clip( torch.distributions.Categorical(logits=logits).sample().detach().cpu().numpy(), a_min=0, a_max=5)

    def unflatten_genomes(self, flat_genomes):
        params = {}
        offset = 0
        for name, shape, size in self.parameter_specs:
            values = flat_genomes[:, offset : offset + size]
            params[name] = values.reshape((flat_genomes.shape[0],) + shape)
            offset += size
        return params

    def evaluate_population(self, population, eval_steps):
        metadata = []
        flat_genomes = torch.as_tensor(population, device=self.device, dtype=torch.float32)
        params = self.unflatten_genomes(flat_genomes)

        obs = self.env.reset()
        returns = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)

        for _ in range(eval_steps):
            actions = self.act_for_batch(obs, params)
            obs, rewards, step_dones, infos = self.env.step(actions)
            self.total_env_steps += self.num_envs
            returns += rewards * (~dones)
            dones |= step_dones
            self.maybe_log_env_speed()

        agent_stats = self.env.get_attr("agent_stats")
        for stats in agent_stats:
            metadata.append(stats[-1] if stats else {})

        return returns, metadata

    def maybe_log_env_speed(self):
        now = time.monotonic()
        elapsed = now - self.last_speed_log_time
        if elapsed < self.log_interval_seconds:
            return
        step_delta = self.total_env_steps - self.last_speed_log_steps
        steps_per_second = step_delta / elapsed
        print(
            json.dumps(
                {
                    "total_env_steps": self.total_env_steps,
                    "env_steps_per_second": steps_per_second,
                }
            ),
            flush=True,
        )
        self.last_speed_log_time = now
        self.last_speed_log_steps = self.total_env_steps

    def mutate(self, genome):
        noise = self.rng.normal(0.0, self.mutation_std, size=self.genome_dim).astype(
            np.float32
        )
        return genome + noise

    def next_generation(self, population, fitness):
        ranked_indices = np.argsort(fitness)[::-1]
        ranked_population = population[ranked_indices]
        best1, best2, best3, best4 = ranked_population[:4]
        lower_ranked = ranked_population[4:]

        new_population = [best1.copy(), best2.copy(), best3.copy(), best4.copy()]
        new_population.extend(self.mutate(best1) for _ in range(8))
        new_population.extend(self.mutate(best2) for _ in range(4))
        new_population.extend(self.mutate(best3) for _ in range(4))
        new_population.extend(self.mutate(best4) for _ in range(4))

        sampled_lower = lower_ranked[
            self.rng.choice(len(lower_ranked), size=8, replace=False)
        ]
        new_population.extend(self.mutate(genome) for genome in sampled_lower)

        self.mutation_std = max(
            self.min_mutation_std, self.mutation_std * self.mutation_decay
        )
        return np.stack(new_population, axis=0)

    def save_checkpoint(self, checkpoint_path, generation, best_fitness, best_genome, config):
        load_flat_parameters(self.policy, best_genome)
        payload = {
            "generation": generation,
            "best_fitness": float(best_fitness),
            "best_genome": best_genome,
            "model_state_dict": self.policy.state_dict(),
            "mutation_std": self.mutation_std,
            "config": config,
        }
        torch.save(payload, checkpoint_path)

    def train(self, generations, population, config, save_every):
        best_fitness = -np.inf
        best_genome = population[0].copy()
        eval_steps = 10000

        for generation in range(generations):
            round_start = time.monotonic()
            
            # --- RETRY LOGIC INJECTION ---
            max_retries = 10
            for attempt in range(max_retries):
                try:
                    fitness, metadata = self.evaluate_population(population, eval_steps)
                    break  # Break out of retry loop if successful
                
                # --- EXCEPTION HANDLING BLOCK ---
                except Exception as e:
                    print(f"\n{'='*60}", flush=True)
                    print(f"[CRITICAL ERROR] Parent caught {type(e).__name__} (Attempt {attempt + 1}/{max_retries})!", flush=True)
                    print("--- FULL TRACEBACK ---", flush=True)
                    traceback.print_exc()
                    
                    # --- THE ACTUAL DIAGNOSTIC CHECK ---
                    if hasattr(self.env, 'processes'):
                        for i, p in enumerate(self.env.processes):
                            if not p.is_alive():
                                exitcode = p.exitcode
                                if exitcode == -9:
                                    print(f"-> Worker {i} was KILLED by the OS (SIGKILL / Exit Code -9).", flush=True)
                                    print("   Diagnosis: You are running Out Of Memory (RAM or VRAM). Decrease num_cpu or check for memory leaks.", flush=True)
                                elif exitcode == -11:
                                    print(f"-> Worker {i} SEGFAULTED (SIGSEGV / Exit Code -11).", flush=True)
                                    print("   Diagnosis: C/C++ crash inside PyTorch, Numpy, or PyBoy. Scroll up to look for a 'faulthandler' dump.", flush=True)
                                else:
                                    print(f"-> Worker {i} died silently with exit code {exitcode}.", flush=True)
                    
                    print(f"{'='*60}\n", flush=True)
                    
                    # --- AGGRESSIVE CLEANUP ---
                    try:
                        if hasattr(self.env, 'processes'):
                            for p in self.env.processes:
                                if p.is_alive():  # Only try to kill the ones still living
                                    p.terminate()           
                                    p.join(timeout=1.0)     
                                    if p.is_alive():
                                        p.kill()            
                    except Exception as cleanup_err:
                        print(f"Cleanup error during worker termination: {cleanup_err}", flush=True)
                    # --------------------------
                        
                    if attempt == max_retries - 1:
                        raise RuntimeError(f"Max retries reached. Environments keep crashing. Last error: {e}")
                        
                    print("Rebuilding environments and retrying generation...", flush=True)
                    self.env = self.env_maker()           # -----------------------------

            gen_best_idx = int(np.argmax(fitness))
            gen_best_fitness = float(fitness[gen_best_idx])
            gen_mean_fitness = float(np.mean(fitness))
            gen_std_fitness = float(np.std(fitness))
            round_elapsed = time.monotonic() - round_start

            if gen_best_fitness > best_fitness:
                best_fitness = gen_best_fitness
                best_genome = population[gen_best_idx].copy()
                self.save_checkpoint(
                    self.session_path / "ga_best.pt",
                    generation,
                    best_fitness,
                    best_genome,
                    config,
                )
            mut_std = self.mutation_std
            print(
                f"round={generation} steps={eval_steps} wall_time_s={round_elapsed:.2f} "
                f"max_reward={gen_best_fitness:.4f} avg_reward={gen_mean_fitness:.4f} "
                f"std_reward={gen_std_fitness:.4f} mutation_std={mut_std}",
                flush=True,
            )

            self.writer.add_scalar("ga/best_fitness", gen_best_fitness, generation)
            self.writer.add_scalar("ga/mean_fitness", gen_mean_fitness, generation)
            self.writer.add_scalar("ga/std_fitness", gen_std_fitness, generation)
            self.writer.add_scalar("ga/mutation_std", self.mutation_std, generation)

            for key in ("x", "y", "map", "coord_count", "badge", "event", "healr", "deaths"):
                values = [entry[key] for entry in metadata if key in entry]
                if values:
                    self.writer.add_scalar(f"env_stats/{key}", float(np.mean(values)), generation)

            if save_every > 0 and (generation + 1) % save_every == 0:
                self.save_checkpoint(
                    self.session_path / f"ga_gen_{generation + 1}.pt",
                    generation,
                    gen_best_fitness,
                    population[gen_best_idx],
                    config,
                )

            population = self.next_generation(population, fitness)
            eval_steps = max(eval_steps + 1, int(np.ceil(eval_steps * 1.015)))

        self.writer.close()
        return best_genome, best_fitness


if __name__ == "__main__":
    seed = 0
    use_wandb_logging = False
    ep_length = 2048 * 80
    sess_id = "runs_ga"
    sess_path = Path(sess_id)
    sess_path.mkdir(exist_ok=True)

    env_config = {
        "headless": True,
        "save_final_state": False,
        "early_stop": False,
        "action_freq": 24,
        "init_state": "./updated_pyboy_init.state",
        "max_steps": ep_length,
        "print_rewards": True,
        "save_video": False,
        "fast_video": True,
        "session_path": sess_path,
        "gb_path": "../PokemonRed.gb",
        "debug": False,
        "reward_scale": 0.5,
        "explore_weight": 0.25,
    }

    num_cpu = 32
    population_size = 32
    generations = 100_000
    elite_count = 4
    init_noise_std = 0.02
    mutation_std = 0.01
    mutation_decay = 0.997
    min_mutation_std = 0.001
    save_every = 10
    recent_action_embed_dim = 4

    print(env_config)

    requested_device = os.environ.get("GA_DEVICE", "cuda").lower()
    if requested_device != "cuda":
        raise RuntimeError(
            f"Unsupported GA_DEVICE value: {requested_device}. This script requires GA_DEVICE=cuda."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script, but CUDA is not available.")
    device = torch.device("cuda")
    default_start_method = "spawn"
    start_method = os.environ.get("GA_START_METHOD", default_start_method)
    print(f"using device: {device}")
    print(f"using vec env start method: {start_method}")

    # --- FACTORY METHOD INJECTION ---
    def make_vec_env():
        return SubprocVecEnv(
            [make_env(i, env_config, seed=seed) for i in range(num_cpu)],
            start_method=start_method,
        )

    env = make_vec_env()
    # --------------------------------

    policy = GeneticPolicy(
        action_count=env.action_space.n,
        event_dim=env.observation_space["events"].shape[0],
        recent_action_dim=recent_action_embed_dim,
    ).to(device)

    trainer = GeneticTrainer(
        env_maker=make_vec_env,  # Passed here
        env=env,
        policy=policy,
        session_path=sess_path,
        population_size=population_size,
        elite_count=elite_count,
        mutation_std=mutation_std,
        mutation_decay=mutation_decay,
        min_mutation_std=min_mutation_std,
        seed=seed,
        device=device,
    )

    if use_wandb_logging:
        import wandb

        run = wandb.init(
            project="pokemon-train",
            id=sess_id,
            name="v2-ga",
            config={
                **env_config,
                "population_size": population_size,
                "elite_count": elite_count,
                "mutation_std": mutation_std,
                "mutation_decay": mutation_decay,
                "min_mutation_std": min_mutation_std,
                "init_noise_std": init_noise_std,
            },
            sync_tensorboard=True,
            monitor_gym=False,
            save_code=True,
        )

    if sys.stdin.isatty():
        file_name = ""
    else:
        file_name = sys.stdin.read().strip()
    
    checkpoint_path = Path(file_name)
    if file_name and checkpoint_path.suffix != ".pt":
        checkpoint_path = checkpoint_path.with_suffix(".pt")

    if file_name and exists(checkpoint_path):
        print("\nloading checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        population = trainer.initialize_population(init_noise_std=init_noise_std)
        population[0] = checkpoint["best_genome"].astype(np.float32)
        trainer.mutation_std = float(checkpoint.get("mutation_std", mutation_std))
    else:
        population = trainer.initialize_population(init_noise_std=init_noise_std)

    best_genome, best_fitness = trainer.train(
        generations=generations,
        population=population,
        config={
            **env_config,
            "population_size": population_size,
            "elite_count": elite_count,
            "mutation_std": mutation_std,
            "mutation_decay": mutation_decay,
            "min_mutation_std": min_mutation_std,
            "init_noise_std": init_noise_std,
            "seed": seed,
        },
        save_every=save_every,
    )

    trainer.save_checkpoint(
        sess_path / "ga_final.pt",
        generations,
        best_fitness,
        best_genome,
        {
            **env_config,
            "population_size": population_size,
            "elite_count": elite_count,
            "mutation_std": trainer.mutation_std,
            "mutation_decay": mutation_decay,
            "min_mutation_std": min_mutation_std,
            "init_noise_std": init_noise_std,
            "seed": seed,
        },
    )

    env.close()

    if use_wandb_logging:
        run.finish()
