from typing import Any, Dict, List

import numpy as np
from scipy.optimize import OptimizeResult
from sklearn.model_selection import GridSearchCV
from spam_detector.classifier.trainer.base import AbstractPipeline, CountVectorDataMixin, MetavoterDataMixin, OptimizerPipelineMixin, SbertVectorDataMixin, SbertVectorOneClassDataMixin, TextDataMixin, skopt_space_to_param_grid
from spam_detector.classifier.base import AbstractClassifier

from spam_detector.util.debug import Log, Timer

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spam_detector.classifier.base import AbstractClassifier

from skopt import gbrt_minimize, gp_minimize

class _AbstractBayesianTrainerPipeline(OptimizerPipelineMixin): # Data loader mixins go first in the order, other mixins follow
    """Default training pipeline, passing in vectors to the classifier and running Bayesian optimization
    """
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        self._o_invalid_param_penalty = invalid_param_penalty # necessary if using Optimizer derived mixins
        self._o_hyperparameter_space: List[Any] = hyperparameter_space # necessary if using Optimizer derived mixins
        self._o_random_state = 99
        self._o_n_calls = n_calls
        self._o_n_jobs = n_jobs
        self.classifier = classifier # necessary for any pipeline
        
        super().__init__()
        
        if self._o_n_calls < 10:
            Log().error(f"Optimizer requires at least 10 calls, passed {self._o_n_calls}, setting to 10.",self)
            self._o_n_calls = 10
        
        Log().info(f"Invalid param penalty : {self._o_invalid_param_penalty}", self)
        Log().info(f"N Calls : {self._o_n_calls}", self)
        Log().info(f"N Jobs : {self._o_n_jobs}", self)
        Log().info(f"Hyperparam space : {self._o_hyperparameter_space}")

    def optimize(self) -> List[Any] | Dict[str, Any]:
        result: OptimizeResult | None = gp_minimize(self.optimizer_objective, self._o_hyperparameter_space, n_calls=self._o_n_calls, random_state=99, n_jobs=6)
        if result != None:
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {-result.fun}", self)
            return result.x
        else:
            Log().error("Optimizer failed to find hyperparameter space correctly")
            return []
        
        
class _AbstractGridSearchCVPipeline(OptimizerPipelineMixin):
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, grid_search_cv_folds = 5, n_jobs = 6, scoring = 'accuracy', n_catagories_from_ranges = 5) -> None:
        self._o_invalid_param_penalty = 0.0 # necessary if using Optimizer derived mixins
        self._o_hyperparameter_space: List[Any] = hyperparameter_space # necessary if using Optimizer derived mixins
        self.classifier = classifier
        self._o_n_jobs = n_jobs
        self._o_grid_search_cv_folds = grid_search_cv_folds
        self._o_scoring = scoring
        self._o_param_grid: Dict[str, List[Any]] = skopt_space_to_param_grid(self._o_hyperparameter_space, n_catagories_from_ranges)
        
        super().__init__()
        
        Log().info(f"Invalid param penalty : {self._o_invalid_param_penalty}", self)
        Log().info(f"N CV Folds : {self._o_grid_search_cv_folds}", self)
        Log().info(f"N Jobs : {self._o_n_jobs}", self)
        Log().info(f"Param grid : {self._o_param_grid}")
        
    def optimize(self) -> List[Any] | Dict[str, Any]:
        try:
            grid = GridSearchCV(
                estimator=self.classifier, 
                param_grid=self._o_param_grid, 
                scoring=self._o_scoring,
                cv=self._o_grid_search_cv_folds,
                n_jobs=self._o_n_jobs,
                error_score = 0.0,
                verbose=3
            )
            grid.fit(self.X_train, self.y_train) # type: ignore
    
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {grid.best_score_}", self)
            return grid.best_params_
    
        except Exception as e:
            Log().error(f"Optimizer failed to find hyperparameter space correctly: {e}")
            return []
        
        
class _AbstractGBRTPipeline(OptimizerPipelineMixin):
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        self._o_invalid_param_penalty = invalid_param_penalty # necessary if using Optimizer derived mixins
        self._o_hyperparameter_space: List[Any] | None = hyperparameter_space # necessary if using Optimizer derived mixins
        self._o_random_state = 99
        self._o_n_calls = n_calls
        self._o_n_jobs = n_jobs
        self.classifier = classifier # necessary for any pipeline
        
        super().__init__()
        
        if self._o_n_calls < 10:
            Log().error(f"Optimizer requires at least 10 calls, passed {self._o_n_calls}, setting to 10.",self)
            self._o_n_calls = 10
        
        Log().info(f"Invalid param penalty : {self._o_invalid_param_penalty}", self)
        Log().info(f"N Calls : {self._o_n_calls}", self)
        Log().info(f"N Jobs : {self._o_n_jobs}", self)
        Log().info(f"Hyperparam space : {self._o_hyperparameter_space}")

    def optimize(self) -> List[Any] | Dict[str, Any]:
        result: OptimizeResult | None = gbrt_minimize(self.optimizer_objective, self._o_hyperparameter_space, n_calls=self._o_n_calls, random_state=99, n_jobs=self._o_n_jobs)
        if result != None:
            Log().info(f"Highest optimizer run score for [{self.classifier.__class__.__name__}] : {-result.fun}", self)
            return result.x
        else:
            Log().error("Optimizer failed to find hyperparameter space correctly")
            return []
        
class _AbstractOptimizerlessPipeline(AbstractPipeline):
    
    def __init__(self, classifier : AbstractClassifier[Any]) -> None:
        self.classifier = classifier
        super().__init__()
        
    def _train(self) -> None:
        self.classifier.fit(getattr(self, 'X_all'), getattr(self, 'y_all'))
        
##  ______ Concrete pipelines ______
        
class BayesianTextTrainerPipeline(_AbstractBayesianTrainerPipeline, TextDataMixin):

    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        super().__init__(classifier, hyperparameter_space, invalid_param_penalty, n_calls, n_jobs)
        
class BayesianSbertTrainerPipeline(_AbstractBayesianTrainerPipeline, SbertVectorDataMixin):
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        super().__init__(classifier, hyperparameter_space, invalid_param_penalty, n_calls, n_jobs)
        
class BayesianCountTrainerPipeline(_AbstractBayesianTrainerPipeline, CountVectorDataMixin):
    
    def __init__(self, classifier : AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty = 0.3, n_calls = 10, n_jobs=6) -> None:
        super().__init__(classifier, hyperparameter_space, invalid_param_penalty, n_calls, n_jobs)
        

class CountTrainerPipeline(_AbstractOptimizerlessPipeline, CountVectorDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any]) -> None:
        super().__init__(classifier)
        
class SbertTrainerPipeline(_AbstractOptimizerlessPipeline, SbertVectorDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any]) -> None:
        super().__init__(classifier)
        
class MetavoterBayesianPipeline(_AbstractBayesianTrainerPipeline, MetavoterDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any], hyperparameter_space, invalid_param_penalty=0.3, n_calls=10, n_jobs=6) -> None:
        super().__init__(classifier, hyperparameter_space, invalid_param_penalty, n_calls, n_jobs)
        
    def _train(self) -> None:
        # Optimize
        timer = Timer()
        timer.start("Optimizer")
        
        # Additional code for the metavoter to automatically set the input size based on current dataset
        self._classifier.set_params(**{'input_size': len(getattr(self, 'X_train')[0])})
        
        ideal_params: List[Any] | Dict[str, Any] = self.optimize()
        timer.stop()
        
        if ideal_params is []:
            raise ValueError("Invalid value received after optimization: optimal hyperparameter list is empty")
        
        # Do final training with best params
        self._final_train(ideal_params)
        
        # Will predict on all outside of hook
        
class MetavoterOptimizerlessPipeline(_AbstractOptimizerlessPipeline, MetavoterDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any]) -> None:
        super().__init__(classifier)
        
    def _train(self) -> None:
        # Additional code for the metavoter to automatically set the input size based on current dataset
        self.classifier.set_params(**{'input_size': len(getattr(self, 'X_train')[0])})
        self.classifier.fit(getattr(self, 'X_all'), getattr(self, 'y_all'))
        

class TextTrainerPipeline(_AbstractOptimizerlessPipeline, TextDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any]) -> None:
        super().__init__(classifier)
        
class OneClassSbertTrainerPipeline(_AbstractOptimizerlessPipeline, SbertVectorOneClassDataMixin):
    
    def __init__(self, classifier: AbstractClassifier[Any]) -> None:
        super().__init__(classifier)


    