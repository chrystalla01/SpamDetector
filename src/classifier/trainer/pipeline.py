
from typing import Any, List

from scipy.optimize import OptimizeResult
from src.classifier.trainer.base import OptimizerPipelineMixin, VectorDataMixin
from src.classifier.base import AbstractClassifier

from src.util.debug import Log

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.classifier.base import AbstractClassifier

from skopt import gp_minimize

class BayesianTrainerPipeline(VectorDataMixin, OptimizerPipelineMixin): # Data loader mixins go first in the order, other mixins follow
    """Default training pipeline, passing in vectors to the classifier and running Bayesian optimization
    """
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        self._o_invalid_param_penalty = 0.3 # necessary if using Optimizer derived mixins
        self._o_hyperparameter_space: List[Any] | None = hyperparameter_space # necessary if using Optimizer derived mixins
        self._o_random_state = 99
        self._o_n_calls = n_calls
        self._o_n_jobs = n_jobs
        self.classifier = classifier # necessary for any pipeline
        
        super().__init__()
        
        if self._o_n_calls < 10:
            Log().error(f"Optimizer requires at least 10 calls, passed {self._o_n_calls}",self)
            
        
        Log().info(f"Invalid param penalty : {self._o_invalid_param_penalty}", self)
        Log().info(f"N Calls : {self._o_n_calls}", self)
        Log().info(f"N Jobs : {self._o_n_jobs}", self)
        Log().info(f"Hyperparam space : {self._o_hyperparameter_space}")

    def optimize(self) -> List[Any]:
        result: OptimizeResult | None = gp_minimize(self.optimizer_objective, self._o_hyperparameter_space, n_calls=self._o_n_calls, random_state=99, n_jobs=6)
        if result != None:
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {-result.fun}", self)
            return result.x
        else:
            Log().error("Optimizer failed to find hyperparameter space correctly")
            return []