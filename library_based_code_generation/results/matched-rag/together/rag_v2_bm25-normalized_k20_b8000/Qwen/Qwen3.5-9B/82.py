class SupervisedMonaiProstateDittoLearner(SupervisedMonaiProstateLearner):
    def __init__(self, config_filename: str, global_epochs: int, personal_epochs: int, task_name: str):
        super().__init__()
        self.config_filename = config_filename
        self.global_epochs = global_epochs
        self.personal_epochs = personal_epochs
        self.task_name = task_name

    def get_training_config(self):
        from monai.networks.nets import UNet
        from torch.optim import SGD
        helper = SupervisedPTDittoHelper(
            model=UNet(),
            optimizer=SGD
        )
        return helper

    def train(self):
        try:
            # Get global model weights
            global_weights = self._get_model_weights()
            
            # Prepare for fedprox loss
            self._prepare_fedprox_loss()
            
            # Load Ditto personalized model info
            personal_info = self._load_ditto_personalized_info()
            
            # Local training of reference model
            self._train_reference_model(global_weights, self.global_epochs)
            
            # Local training of personalized model
            self._train_personalized_model(personal_info, self.personal_epochs)
            
            # Return updated weights of the reference model
            return self._get_model_weights()
        except Exception as e:
            self._handle_exception(e)
        finally:
            self._check_abort_signal()

    def _prepare_fedprox_loss(self):
        pass

    def _load_ditto_personalized_info(self):
        pass

    def _train_reference_model(self, weights, epochs):
        pass

    def _train_personalized_model(self, info, epochs):
        pass

    def _get_model_weights(self):
        pass

    def _handle_exception(self, error):
        pass

    def _check_abort_signal(self):
        pass