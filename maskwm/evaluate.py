import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import time
from pathlib import Path
import json
import hydra
from omegaconf import OmegaConf
import torch
import numpy as np
import stable_worldmodel as swm
from sklearn import preprocessing
from eval import img_transform, get_episodes_length
from maskwm.model import MaskEncoder


@hydra.main(version_base=None, config_path='config/eval', config_name='pusht')
def run(cfg):
    results_path = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    root = results_path.parent
    ckpt = (max(root.glob("train_*/last.ckpt"), key=lambda p:p.stat().st_mtime, default=None)
            if cfg.policy == 'latest' else Path(cfg.policy))
    if not ckpt or not ckpt.is_file():
        raise FileNotFoundError("Specify policy=/path/to/last.ckpt")
    cfg.policy = str(ckpt.resolve())
    train_cfg = OmegaConf.load(ckpt.parent/'config.yaml')
    if train_cfg.data.dataset.frameskip != cfg.plan_config.action_block:
        raise ValueError('action_block must match training frameskip')
    model = hydra.utils.instantiate(train_cfg.model)
    model.encoder = MaskEncoder(model.encoder)
    weights = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict({k[6:]:v for k,v in weights.items() if k.startswith('model.')})
    model.encoder.preview = results_path
    model.cuda().eval().requires_grad_(False)
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = swm.data.load_dataset(cfg.eval.dataset_name, keys_to_cache=cfg.dataset.keys_to_cache)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    config = swm.PlanConfig(**cfg.plan_config)
    solver = hydra.utils.instantiate(cfg.solver, model=model)
    policy = swm.policy.WorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform
    )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices), size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    

    OmegaConf.save(cfg, results_path/'config.yaml', resolve=True)
    np.savez(results_path/'samples.npz', rows=random_episode_indices,
             episodes=eval_episodes, starts=eval_start_idx)
    torch.save(metrics, results_path/'metrics.pt')
    report = json.dumps(dict(metrics=metrics, seconds=end_time-start_time),
                        default=lambda v: v.tolist() if hasattr(v,'tolist') else str(v), indent=2)
    (results_path/cfg.output.filename).write_text(report)
    print(results_path, report, sep='\n')


if __name__ == '__main__':
    run()
