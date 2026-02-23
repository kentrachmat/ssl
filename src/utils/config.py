import os
import re
import yaml
from pathlib import Path
from typing import Any, Dict

class Config:
    def __init__(self, config_dir: str = "configs"):
        self.project_root = Path(__file__).parent.parent.parent
        self.config_dir = self.project_root / config_dir

        if not self.config_dir.exists():
            raise FileNotFoundError(f"Config directory not found: {self.config_dir}")

        self.models = self._load("models.yaml")
        self.training = self._load("training.yaml")
        self.augmentation = self._load("augmentation.yaml")
        self.evaluation = self._load("evaluation.yaml")
        self.paths = self._load("paths.yaml")
        self._substitute_env_vars()

    def _load(self, filename: str) -> Dict[str, Any]:
        filepath = self.config_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        with open(filepath, "r") as f:
            return yaml.safe_load(f)

    def _substitute_env_vars(self):
        self.models = self._substitute_dict(self.models)
        self.training = self._substitute_dict(self.training)
        self.augmentation = self._substitute_dict(self.augmentation)
        self.evaluation = self._substitute_dict(self.evaluation)
        self.paths = self._substitute_dict(self.paths)

    def _substitute_dict(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self._substitute_dict(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._substitute_dict(item) for item in obj]
        elif isinstance(obj, str):
            return self._substitute_string(obj)
        return obj

    def _substitute_string(self, text: str) -> str:
        pattern = re.compile(r'\$\{([^}]+)\}')
        def replacer(match):
            var_name = match.group(1)
            if var_name in os.environ:
                return os.environ[var_name]
            if var_name.lower().endswith('_dir'):
                default_key = var_name.lower()
                if 'defaults' in self.models and default_key in self.models['defaults']:
                    return str(self.project_root / self.models['defaults'][default_key])
            if var_name == 'data_root':
                return str(self.project_root / self.paths.get('data_root', './data'))
            if var_name == 'experiments_root':
                return str(self.project_root / self.paths.get('experiments_root', './experiments'))
            return match.group(0)
        return pattern.sub(replacer, text)

    def get_model_path(self, model_key: str) -> Path:
        if model_key not in self.models['models']:
            raise KeyError(f"Model '{model_key}' not found in configuration")
        return Path(self.models['models'][model_key]['path'])

    def get_dataset_path(self, dataset: str, split: str = "train", processed: bool = True) -> Path:
        if dataset not in self.paths['datasets']:
            raise KeyError(f"Dataset '{dataset}' not found in configuration")
        dir_key = 'processed' if processed else 'raw'
        base_path = Path(self.paths['datasets'][dataset][dir_key])
        return base_path / f"{split}.csv"

    def get_augmented_path(self, dataset: str, filename: str = "train.csv") -> Path:
        if dataset not in self.paths['datasets']:
            raise KeyError(f"Dataset '{dataset}' not found in configuration")
        return Path(self.paths['datasets'][dataset]['augmented']) / filename

    def get_training_run_dir(self, dataset: str, model: str, config: str, num_samples: int, run_id: str) -> Path:
        base_path = Path(self.paths['training_runs'])
        run_name = f"{run_id}_{model}_{config}_N{num_samples}_gpus2"
        return base_path / dataset / model / run_name

    def get_evaluation_results_dir(self, dataset: str) -> Path:
        return Path(self.paths['evaluation_results']) / dataset

_config_instance = None

def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance
