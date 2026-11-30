class SupervisedMonaiProstateDittoLearner(SupervisedMonaiProstateLearner):
    def __init__(self, train_config_filename, num_agg_epochs, num_ditto_epochs, task_name):
        super().__init__()
        self.train_config_filename = train_config_filename
        self.num_agg_epochs = num_agg_epochs
        self.num_ditto_epochs = num_ditto_epochs
        self.task_name = task_name
        self.helper = SupervisedPTDittoHelper()
        self.model = UNet()
        self.optimizer = Adam(self.helper.parameters())

    def train_config(self):
        super().__init__()
        self.helper = SupervisedPTDittoHelper()
        self.model = UNet()
        self.optimizer = Adam(self.helper.parameters())

    def train(self):
        while not comm_a.abort():
            received_weights = comm_a.receive()
            _receive_and_update_model(self.helper, received_weights)
            personalized_model = _load_local_model()
            self._train_local_reference()
            self._train_local_personalized(personalized_model)
            self._validate_ditto_model()
            delta_model = self._compute_delta_model()
            shareable_obj = self._create_shareable_object(delta_model)
            return shareable_obj

    def _train_local_reference(self):
        pass

    def _train_local_personalized(self, personalized_model):
        pass

    def _validate_ditto_model(self):
        pass

    def _compute_delta_model(self):
        pass

    def _create_shareable_object(self, delta_model):
        pass