class SupervisedMonaiProstateDittoLearner(SupervisedMonaiProstateLearner):
    def __init__(self, config_filename: str, global_epochs: int, personal_epochs: int, task_name: str):
        super().__init__()
        self.config_filename = config_filename
        self.global_epochs = global_epochs
        self.personal_epochs = personal_epochs
        self.task_name = task_name

    def configure_training(self):
        from monai.networks.nets import UNet
        from torch.optim import SGD
        self.helper = SupervisedPTDittoHelper(
            model=UNet(),
            optimizer=SGD
        )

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
            if self._should_abort():
                self._stop_training()