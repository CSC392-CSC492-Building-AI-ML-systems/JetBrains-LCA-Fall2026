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
            _train_local_reference(self.helper)
            _train_local_personalized(self.helper, personalized_model)
            _validate_ditto_model(self.helper)
            delta_model = _compute_delta_model(self.helper, personalized_model)
            shareable_obj = _create_shareable_object(self.helper)
            return shareable_obj