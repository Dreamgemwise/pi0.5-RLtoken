"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
import numpy as np
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.rtc_config as _rtc_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.fr3_cartesian_policy as fr3_cartesian_policy
import openpi.policies.fr3_fire_policy as fr3_fire_policy
import openpi.policies.libero_policy as libero_policy
import openpi.shared.download as _download
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
FR3_JOINT7_POLICY_OFFSET = np.float32(np.pi / 4.0)
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.MakeActionLossMask(model_config.action_dim),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.MakeActionLossMask(model_config.action_dim),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class FR3Repack(_transforms.DataTransformFn):
    """Map fr3_pick_block (LeRobot v2.1) fields to DroidInputs expected keys.

    observation.state (8,) is split into joint_position (7) + gripper_position (1).
    """

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation.state"], dtype=np.float32)
        joint_position = state[..., :7].copy()
        joint_position[..., 6] -= FR3_JOINT7_POLICY_OFFSET
        out = {
            "observation/exterior_image_1_left": data["observation.images.exterior_image_1_left"],
            "observation/wrist_image_left": data["observation.images.wrist_image_left"],
            "observation/joint_position": joint_position,
            "observation/gripper_position": state[..., 7:8],
            "actions": np.asarray(data["action"], dtype=np.float32),
        }
        if "action_is_pad" in data:
            out["action_is_pad"] = np.asarray(data["action_is_pad"], dtype=np.bool_)
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class LeRobotFR3DataConfig(DataConfigFactory):
    """Data config for FR3 LeRobot datasets collected by examples/fr3_realtime/data_collector.py."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(inputs=[FR3Repack()])
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # LeRobot column is named "action" (singular); default is ("actions",).
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotFR3CartesianDataConfig(DataConfigFactory):
    """Raw joint-state observations and next-frame absolute flange pose labels."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(inputs=[fr3_cartesian_policy.FR3CartesianRepack()]),
            data_transforms=_transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotFR3CartesianPoseStateDataConfig(DataConfigFactory):
    """Cartesian pose observations and next-frame absolute flange-pose labels."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(inputs=[fr3_cartesian_policy.FR3CartesianPoseStateRepack()]),
            data_transforms=_transforms.Group(
                inputs=[fr3_cartesian_policy.FR3CartesianPoseStateInputs(model_type=model_config.model_type)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotFR3FIReDataConfig(DataConfigFactory):
    """Fixed-observation EEF-relative future poses for FIRe's six-DoF VLA."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(inputs=[fr3_fire_policy.FR3FIReRepack()]),
            data_transforms=_transforms.Group(
                inputs=[fr3_fire_policy.FR3FIReInputs(model_type=model_config.model_type)],
                outputs=[fr3_fire_policy.FR3FIReOutputs()],
            ),
            model_transforms=ModelTransformFactory()(model_config),
            # Each row stores an absolute next-pose alongside its SI delta.
            # Repack recomputes ALL future rows against the current observation.
            action_sequence_keys=("target.eef_pose", "target.gripper_position"),
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of microbatches averaged before one optimizer update.
    # The default preserves the existing single-batch training behavior.
    gradient_accumulation_steps: int = 1
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000
    checkpoint_max_to_keep: int = 100

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.checkpoint_max_to_keep < 1:
            raise ValueError("checkpoint_max_to_keep must be positive")


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=200_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="models/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # FR3 smoke-test config. LoRA + local checkpoint + tiny step budget, only for verifying the pipeline.
    #
TrainConfig(
    name="pi05_fr3_lora",  # 改个名更清晰，比如 "pi05_fr3_lora"
    model=pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=16,                       # 改：dummy 时用了 8，真模型对齐预训练用 16
        paligemma_variant="gemma_2b_lora",       # 改：dummy -> gemma_2b_lora
        action_expert_variant="gemma_300m_lora", # 改:dummy -> gemma_300m_lora
    ),
    data=LeRobotFR3DataConfig(
        repo_id="fr3_pick_up_cup",
        base_config=DataConfig(prompt_from_task=True),
        assets=AssetsConfig(
            assets_dir="models/pi05_droid/assets",
            asset_id="droid",
        ),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "models/pi05_droid/params"                # 改：载入本地 pi05_droid 预训练
    ),
    freeze_filter=nnx.Any(                          # LoRA 小数据微调：冻结 LLM 非 LoRA 和视觉编码器
        pi0_config.Pi0Config(
            pi05=True, action_dim=32, action_horizon=16,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        nnx_utils.PathRegex(".*img.*"),
    ),
    ema_decay=None,
    num_train_steps=200_000,    # 改：50 -> 10000
    batch_size=3,      # 2 个 device 时可直接跑通；后续再按显存上调
    save_interval=2_000,
    log_interval=50,
    keep_period=2_0000,
    wandb_enabled=False,       # 先关掉避免阻塞；要开就先 `wandb login` 一次
),
    #
    # Red-block checkpoint: VLM LoRA with a fully trained action expert.
    TrainConfig(
        name="pi05_fr3_red_block_123eps_vlm_lora_action_full",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m",
        ),
        data=LeRobotFR3DataConfig(
            repo_id="fr3_insert_red_block_into_green_block_clean_123eps",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(assets_dir="models/pi05_droid/assets", asset_id="droid"),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_droid/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=2_000, peak_lr=5.0e-6, decay_steps=40_000, decay_lr=5.0e-7,
        ),
        optimizer=_optimizer.AdamW(
            b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10, clip_gradient_norm=1.0,
        ),
        freeze_filter=nnx.Any(
            pi0_config.Pi0Config(
                pi05=True,
                action_dim=32,
                action_horizon=16,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m",
            ).get_freeze_filter(),
            nnx_utils.PathRegex(".*img.*"),
        ),
        ema_decay=None,
        seed=42,
        batch_size=4,
        num_workers=2,
        fsdp_devices=1,
        num_train_steps=40_000,
        save_interval=5_000,
        log_interval=50,
        keep_period=10_000,
        wandb_enabled=False,
    ),
    # Absolute joint-position policy, based on tea_mem's pure pi05_agilex
    # recipe. FR3 retains two views and eight physical action dimensions.
    TrainConfig(
        name="pi05_fr3_insert_joint_position",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=50,
            max_token_len=200,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m",
        ),
        data=LeRobotFR3DataConfig(
            repo_id="fr3_insert_red_block_into_green_block_clean_123eps_joint_position",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="assets/pi05_fr3_insert_joint_position",
                asset_id="fr3_insert_red_block_into_green_block_clean_123eps_joint_position",
            ),
        ),
        # Start position learning from the original official pi05_base weights.
        # Never fall back to a DROID or task-finetuned velocity checkpoint.
        weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=2_000, peak_lr=5e-5, decay_steps=20_000, decay_lr=5e-6,
        ),
        # Full visual training exceeded the local 24 GB GPU during the real
        # smoke test. Keep the action expert fully trainable and VLM LoRA,
        # freezing the image encoder as the local memory adaptation to tea_mem.
        freeze_filter=nnx.Any(
            pi0_config.Pi0Config(
                pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m",
            ).get_freeze_filter(),
            nnx_utils.PathRegex(".*img.*"),
        ),
        ema_decay=None,
        seed=42,
        batch_size=1,  # RTX 5090 D v2 has 24 GB; tea_mem uses batch 16.
        gradient_accumulation_steps=16,
        num_workers=0,
        fsdp_devices=1,
        num_train_steps=30_000,
        save_interval=1_000,
        log_interval=10,
        keep_period=15_000,
        checkpoint_max_to_keep=2,
        wandb_enabled=False,
        policy_metadata={
            "action_space": "joint_position",
            "policy_dt": 1.0 / 15.0,
            "action_dt": 1.0 / 15.0,
            "action_horizon": 50,
            "action_dim": 8,
            "joint7_input_offset_rad": float(FR3_JOINT7_POLICY_OFFSET),
            "joint7_output_offset_rad": 0.0,
            "gripper_convention": "closed_fraction",
            "rtc_enabled": False,
            "initialization_model": "pi05_base",
        },
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
]

# The RTC sampler has the same parameter tree as its training counterpart.
# Keep model shape, data transforms, prompt and normalization assets identical.
_position_training = next(config for config in _CONFIGS if config.name == "pi05_fr3_insert_joint_position")
# A server GPU has 96 GB, so restore tea_mem's trainable image encoder and
# true batch 16 instead of the local 24 GB memory adaptations. Use one GPU
# while the server's NCCL multi-GPU initialization is unavailable.
_CONFIGS.append(
    dataclasses.replace(
        _position_training,
        name="pi05_fr3_insert_joint_position_server",
        freeze_filter=_position_training.model.get_freeze_filter(),
        batch_size=16,
        gradient_accumulation_steps=1,
        fsdp_devices=1,
        num_workers=4,
        num_train_steps=20_000,
        policy_metadata={
            **_position_training.policy_metadata,
            "training_recipe": "tea_mem_joint_position_server",
            "training_image_encoder_frozen": False,
        },
    )
)
# A separate experiment for genuine full fine-tuning. The existing 20k server
# recipe uses VLM LoRA, even though its visual encoder and action expert train
# in full. Do not silently change that checkpoint's parameter structure.
_position_full_training = dataclasses.replace(
    _position_training,
    name="pi05_fr3_insert_joint_position_full_server",
    model=dataclasses.replace(
        _position_training.model,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
    ),
    freeze_filter=nnx.Nothing,
    batch_size=16,
    gradient_accumulation_steps=1,
    fsdp_devices=1,
    num_workers=4,
    num_train_steps=40_000,
    lr_schedule=_optimizer.CosineDecaySchedule(
        # Optax decay_steps includes warmup: 2k warmup + 38k cosine decay.
        warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
    ),
    ema_decay=None,
    keep_period=10_000,
    policy_metadata={
        **_position_training.policy_metadata,
        "training_recipe": "joint_position_full_finetune_server_40k",
        "training_image_encoder_frozen": False,
        "training_vlm_frozen": False,
        "training_action_expert_frozen": False,
        "training_uses_lora": False,
        "training_num_steps": 40_000,
    },
)
_CONFIGS.append(_position_full_training)
_CONFIGS.append(
    dataclasses.replace(
        _position_full_training,
        name="pi05_fr3_insert_joint_position_full_rtc",
        model=_rtc_config.Pi0RTCConfig(
            **{field.name: getattr(_position_full_training.model, field.name)
               for field in dataclasses.fields(pi0_config.Pi0Config)}
        ),
        policy_metadata={**_position_full_training.policy_metadata, "rtc_enabled": True},
    )
)
_CONFIGS.append(
    dataclasses.replace(
        _position_training,
        name="pi05_fr3_insert_joint_position_rtc",
        model=_rtc_config.Pi0RTCConfig(
            **{field.name: getattr(_position_training.model, field.name) for field in dataclasses.fields(pi0_config.Pi0Config)}
        ),
        policy_metadata={**_position_training.policy_metadata, "rtc_enabled": True},
    )
)

# Cartesian outputs are a separate action contract from both FR3 velocity and
# joint-position policies. The two observed camera views and raw-joint input
# convention remain unchanged. Server memory permits the original trainable
# visual encoder recipe rather than the local 24 GB adaptation.
_cartesian_model = pi0_config.Pi0Config(
    pi05=True,
    action_dim=32,
    action_horizon=50,
    max_token_len=200,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m",
)
_CONFIGS.append(
    TrainConfig(
        name="pi05_fr3_insert_cartesian_flange_server",
        model=_cartesian_model,
        data=LeRobotFR3CartesianDataConfig(
            repo_id="fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="assets/pi05_fr3_insert_cartesian_flange",
                asset_id="fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=2_000, peak_lr=5e-5, decay_steps=20_000, decay_lr=5e-6,
        ),
        freeze_filter=_cartesian_model.get_freeze_filter(),
        ema_decay=None,
        seed=42,
        batch_size=8,
        gradient_accumulation_steps=1,
        num_workers=4,
        fsdp_devices=1,
        num_train_steps=20_000,
        save_interval=1_000,
        log_interval=10,
        keep_period=10_000,
        checkpoint_max_to_keep=2,
        wandb_enabled=False,
        policy_metadata={
            "action_space": "absolute_cartesian_pose",
            "pose_kind": "nominal_model_base_to_flange_fk",
            "base_frame": "fr3_link0",
            "target_frame": "fr3_link8",
            "position_units": "m",
            "orientation": "quaternion_xyzw",
            "observation_state": "joint_position_plus_gripper",
            "dataset_observation_column": "observation.joint_state",
            "policy_dt": 1.0 / 15.0,
            "action_dt": 1.0 / 15.0,
            "action_horizon": 50,
            "action_dim": 8,
            "joint7_input_offset_rad": float(FR3_JOINT7_POLICY_OFFSET),
            "joint7_output_offset_rad": 0.0,
            "gripper_convention": "closed_fraction",
            "rtc_enabled": False,
            "initialization_model": "pi05_base",
            "training_recipe": "cartesian_flange_vlm_lora_action_full_server",
            "training_image_encoder_frozen": False,
        },
    )
)

# Separate 40k experiment: full action expert, language and image LoRA.
# Keep the previous Cartesian 20k parameter tree and checkpoints unchanged.
_cartesian_lora40k_model = dataclasses.replace(
    _cartesian_model, image_lora_rank=16, image_lora_alpha=16.0,
)
_cartesian_lora40k_training = dataclasses.replace(
    next(config for config in _CONFIGS if config.name == "pi05_fr3_insert_cartesian_flange_server"),
    name="pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k",
    model=_cartesian_lora40k_model,
    freeze_filter=nnx.Any(
        _cartesian_lora40k_model.get_freeze_filter(),
        nnx.All(nnx_utils.PathRegex(".*img.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*"))),
    ),
    num_train_steps=40_000,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
    ),
    policy_metadata={
        **next(config for config in _CONFIGS if config.name == "pi05_fr3_insert_cartesian_flange_server").policy_metadata,
        "training_recipe": "cartesian_flange_language_image_lora_action_full_40k",
        "training_image_encoder_frozen": False,
        "training_image_backbone_frozen": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 16,
        "image_lora_alpha": 16.0,
        "language_lora_rank": 16,
        "optimizer_updates": 40_000,
    },
)
_CONFIGS.append(_cartesian_lora40k_training)

# Independent joint-angle 40k experiment: keep the absolute hardware-joint
# labels and their own normalization, with LoRA in both perception backbones.
_position_lora40k_model = dataclasses.replace(
    _position_training.model, image_lora_rank=16, image_lora_alpha=16.0,
)
_position_lora40k_training = dataclasses.replace(
    _position_training,
    name="pi05_fr3_insert_joint_position_vlm_lora_action_full_40k",
    model=_position_lora40k_model,
    freeze_filter=nnx.Any(
        _position_lora40k_model.get_freeze_filter(),
        nnx.All(nnx_utils.PathRegex(".*img.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*"))),
    ),
    batch_size=8,
    gradient_accumulation_steps=1,
    fsdp_devices=1,
    num_workers=4,
    num_train_steps=40_000,
    keep_period=10_000,
    ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
    ),
    policy_metadata={
        **_position_training.policy_metadata,
        "training_recipe": "joint_position_language_image_lora_action_full_40k",
        "training_image_encoder_frozen": False,
        "training_image_backbone_frozen": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 16,
        "image_lora_alpha": 16.0,
        "language_lora_rank": 16,
        "optimizer_updates": 40_000,
    },
)
_CONFIGS.append(_position_lora40k_training)
_CONFIGS.append(
    dataclasses.replace(
        _position_lora40k_training,
        name="pi05_fr3_insert_joint_position_vlm_lora_action_full_40k_rtc",
        model=_rtc_config.Pi0RTCConfig(
            **{field.name: getattr(_position_lora40k_model, field.name)
               for field in dataclasses.fields(pi0_config.Pi0Config)}
        ),
        policy_metadata={**_position_lora40k_training.policy_metadata, "rtc_enabled": True},
    )
)

# New Cartesian experiment: full SigLIP and action expert, language-only LoRA.
# Keep all earlier 20k/40k recipes and their parameter trees unchanged.
_cartesian_vision_full40k_model = dataclasses.replace(
    _cartesian_model, image_lora_rank=0,
)
_cartesian_vision_full40k_training = dataclasses.replace(
    next(config for config in _CONFIGS if config.name == "pi05_fr3_insert_cartesian_flange_server"),
    name="pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k",
    model=_cartesian_vision_full40k_model,
    freeze_filter=_cartesian_vision_full40k_model.get_freeze_filter(),
    batch_size=8,
    gradient_accumulation_steps=1,
    fsdp_devices=1,
    num_workers=4,
    num_train_steps=40_000,
    keep_period=10_000,
    ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
    ),
    policy_metadata={
        **next(config for config in _CONFIGS if config.name == "pi05_fr3_insert_cartesian_flange_server").policy_metadata,
        "training_recipe": "cartesian_flange_vision_full_action_full_language_lora_40k",
        "training_image_encoder_frozen": False,
        "training_image_backbone_frozen": False,
        "training_image_encoder_full": True,
        "training_language_backbone_frozen": True,
        "training_action_expert_full": True,
        "image_lora_rank": 0,
        "language_lora_rank": 16,
        "optimizer_updates": 40_000,
    },
)
_CONFIGS.append(_cartesian_vision_full40k_training)

# FIRe preparation: DROID initialization with seven trained action dimensions and eight wire channels.
# FIRe publishes its serving/residual loop, not a VLA SFT training recipe.
_fire_model = pi0_config.Pi0Config(
    pi05=True, action_dim=32, action_horizon=15, max_token_len=200,
    paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m",
    image_lora_rank=0,
)
_CONFIGS.append(
    TrainConfig(
        name="pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k",
        model=_fire_model,
        data=LeRobotFR3FIReDataConfig(
            repo_id="fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                assets_dir="assets/pi05_fr3_fire_delta7",
                asset_id="fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_droid/params"),
        freeze_filter=_fire_model.get_freeze_filter(),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
        ),
        ema_decay=None, seed=42, batch_size=8, gradient_accumulation_steps=1,
        num_workers=4, fsdp_devices=1, num_train_steps=40_000,
        save_interval=1_000, keep_period=10_000, checkpoint_max_to_keep=2,
        log_interval=10, wandb_enabled=False,
        policy_metadata={
            "action_space": "fire_eef_relative_pose_delta_gripper",
            "action_dim": 7, "wire_action_dim": 8, "model_action_dim": 32, "action_horizon": 15,
            "last_output_padding_zero": True, "padding_dimensions_excluded_from_loss": True,
            "action_anchor": "single_request_observation_pose_for_entire_chunk",
            "translation_frame": "observation_eef_local",
            "translation_scale_m": 0.05,
            "rotation_representation": "relative_euler_xyz_rad",
            "policy_dt": 1.0 / 15.0, "action_dt": 1.0 / 15.0,
            "base_frame": "fr3_link0", "target_frame": "fr3_link8",
            "pose_kind": "nominal_model_base_to_flange_fk",
            "state_layout": "xyz_quaternion_wxyz_two_derived_finger_positions",
            "state_dim": 9, "tool_transform_applied": False,
            "finger_positions_source": "derived_from_original_closed_fraction_and_0.08m_max_width",
            "third_camera_recorded": False, "historical_force_recorded": False,
            "gripper_action_included": True, "gripper_convention": "closed_fraction",
            "dataset_phase": "all", "rtc_enabled": False,
            "initialization_model": "pi05_droid",
            "training_recipe": "fire_droid_delta7_vision_full_action_full_language_lora_40k",
            "training_image_encoder_full": True, "training_action_expert_full": True,
            "training_language_backbone_frozen": True, "image_lora_rank": 0,
            "language_lora_rank": 16, "optimizer_updates": 40_000,
            "fire_reference_commit": "8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733",
            "fire_execution_chunk_size": 8, "fire_prefetch_after_steps": 4,
            "training_stage": "vla_sft_preparation_for_force_informed_residual",
        },
    )
)

# Absolute hardware joint-angle control from official DROID, independent of
# the FIRe relative-pose experiment running on the other GPU.
_joint_droid_model = dataclasses.replace(
    _position_training.model, action_horizon=15, image_lora_rank=0,
)
_joint_droid_training = dataclasses.replace(
    _position_training,
    name="pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k",
    model=_joint_droid_model,
    data=dataclasses.replace(
        _position_training.data,
        assets=AssetsConfig(
            assets_dir="assets/pi05_fr3_joint_droid_h15",
            asset_id="fr3_insert_red_block_into_green_block_clean_123eps_joint_position",
        ),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_droid/params"),
    freeze_filter=_joint_droid_model.get_freeze_filter(),
    batch_size=8, gradient_accumulation_steps=1, num_workers=4, fsdp_devices=1,
    num_train_steps=40_000, keep_period=10_000, ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=2_000, peak_lr=5e-5, decay_steps=40_000, decay_lr=5e-6,
    ),
    policy_metadata={
        **_position_training.policy_metadata,
        "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8,
        "model_action_dim": 32, "joint_action_units": "raw_hardware_radians",
        "initialization_model": "pi05_droid",
        "training_recipe": "joint_droid_vision_full_action_full_language_lora_40k",
        "training_image_encoder_full": True, "training_action_expert_full": True,
        "training_language_backbone_frozen": True, "image_lora_rank": 0,
        "language_lora_rank": 16, "optimizer_updates": 40_000,
    },
)
_CONFIGS.append(_joint_droid_training)
_CONFIGS.append(
    dataclasses.replace(
        _joint_droid_training,
        name=_joint_droid_training.name + "_rtc",
        model=_rtc_config.Pi0RTCConfig(
            **{field.name: getattr(_joint_droid_model, field.name)
               for field in dataclasses.fields(pi0_config.Pi0Config)}
        ),
        policy_metadata={**_joint_droid_training.policy_metadata, "rtc_enabled": True},
    )
)

# DROID-initialized Cartesian H15 experiment; retain the original base/H50 runs.
_cartesian_droid_model = dataclasses.replace(
    _cartesian_vision_full40k_model, action_horizon=15,
)
_cartesian_droid_training = dataclasses.replace(
    _cartesian_vision_full40k_training,
    name="pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k",
    model=_cartesian_droid_model,
    data=dataclasses.replace(
        _cartesian_vision_full40k_training.data,
        assets=AssetsConfig(
            assets_dir="assets/pi05_fr3_cartesian_droid_h15",
            asset_id="fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange",
        ),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("models/pi05_droid/params"),
    freeze_filter=_cartesian_droid_model.get_freeze_filter(),
    policy_metadata={
        **_cartesian_vision_full40k_training.policy_metadata,
        "action_horizon": 15, "action_dim": 8, "wire_action_dim": 8,
        "model_action_dim": 32, "initialization_model": "pi05_droid",
        "training_recipe": "cartesian_flange_droid_vision_full_action_full_language_lora_40k",
    },
)
_CONFIGS.append(_cartesian_droid_training)
_CONFIGS.append(
    dataclasses.replace(
        _cartesian_droid_training,
        name=_cartesian_droid_training.name + "_rtc",
        model=_rtc_config.Pi0RTCConfig(
            **{field.name: getattr(_cartesian_droid_model, field.name)
               for field in dataclasses.fields(pi0_config.Pi0Config)}
        ),
        policy_metadata={**_cartesian_droid_training.policy_metadata, "rtc_enabled": True},
    )
)

# Independent Cartesian-state experiment: the same H15 Cartesian action labels
# now condition on observation.state, with their own state normalization assets.
# Initialize from official pi05_droid rather than any previous FR3 fine-tune.
_cartesian_pose_state_droid_training = dataclasses.replace(
    _cartesian_droid_training,
    name="pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k",
    data=LeRobotFR3CartesianPoseStateDataConfig(
        repo_id=_cartesian_droid_training.data.repo_id,
        base_config=DataConfig(prompt_from_task=True),
        assets=AssetsConfig(
            assets_dir="assets/pi05_fr3_cartesian_pose_state_droid_h15",
            asset_id=_cartesian_droid_training.data.assets.asset_id,
        ),
    ),
    policy_metadata={
        **_cartesian_droid_training.policy_metadata,
        "observation_state": "cartesian_pose_plus_gripper",
        "dataset_observation_column": "observation.state",
        "state_layout": "xyz_quaternion_xyzw_gripper_closed_fraction",
        "state_dim": 8,
        "state_base_frame": "fr3_link0",
        "state_target_frame": "fr3_link8",
        "state_position_units": "m",
        "state_orientation": "quaternion_xyzw",
        "state_pose_kind": "nominal_model_base_to_flange_fk",
        "state_gripper_convention": "closed_fraction",
        "policy_observation_pose_key": "observation/cartesian_pose",
        "policy_observation_gripper_key": "observation/gripper_position",
        "joint7_input_offset_rad": 0.0,
        "joint7_output_offset_rad": 0.0,
        "tool_transform_applied": False,
        "training_recipe": "cartesian_pose_state_droid_vision_full_action_full_language_lora_40k",
        "optimizer_updates": 40_000,
    },
)
_CONFIGS.append(_cartesian_pose_state_droid_training)

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS = [config for config in _CONFIGS if config.name == "pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k"]
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
