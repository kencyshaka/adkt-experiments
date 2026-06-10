class Config:
    def __init__(self):
        # configuration for the model architecture a
        self.hidden = 512
        self.layers = 2

        # configuration for loss type
        self.loss_type = "FL"    # [BCE-1, BCE-2, FL, CB-BCE, CBloss, R-BCE-Focal, NTR-Focal, DBloss-noFocal, CBloss-ntr, DBloss]
        self.fl_alpha = 0.96,        # class-balanced loss beta [0.5,0.9,0.99,0.999]
        self.fl_gamma = 2.31,
        self.cb_beta = 0.955, # focal loss gamma [0.5,1,2]
        self.mp_alpha = 0.93,        # [0.1,0.5,1]
        self.mp_beta = 1.53,           # [10,1,0.5,5]
        self.mp_gamma = 0.89,       # [0.9,0.99,0.999]

        # configurations for the input features of the models
        self.code_path_length = 8
        self.code_path_width = 2
        self.model_type = "DKT"                     # [E-Code-DKT,R-Code-DKT,P-Code-DKT,DKT,Code-DKT]
        self.model_type_errors_only = "DKT"  # [E-Code-DKT,R-Code-DKT,P-Code-DKT,DKT,Code-DKT]
        self.MAX_CODE_LEN = 100
        self.MAX_QUESTION_LEN_partI = 768           # 768
        self.MAX_QUESTION_LEN_partII = 128          # 128
        self.Reference_LEN = 200
        self.embedds_type = "t100"
        self.ErrorID_LEN = 8

        # configuration for the training
        self.general = True
        self.cold_start = 'student'  # [None, 'student', 'problem']
        self.cold_start_assignment = 487  # assignment for cold start problem
        self.two_step = False
        self.inference_only = False
        self.assignment_list = [439, 487, 492, 494, 502]
        self.number_of_assignments = 1
        self.length = 100
        self.questions = 50
        self.frequency = 20
        self.assignment = 494                 # A1 = 439, A2 = 487, A3 = 492, A4 = 494, A5 - 502
        self.bs = 16                            # 128
        self.epochs = 45  # 70                # 40
        self.lr = 0.0004 # 0.0005, 0.0085
        self.Prediction = "ErrorIDs"            # [Performance, ErrorIDs]
        self.train_with_val = False      #set to true to allow validation to be part of training after hyperparameter tuning
        self.train_errors_only = False # [True, False]
        self.data_category = "general"   # ["overall","head", "medium","tail"]
        self.number_errors = 0                 # [1,0] 0-for all and 1-for only one error prediction

        self.oneVsAll = False                  # make sure number_error !=1 , train_errors_only = True  , dynamic = False ,single_threshold = True   so that if set to  True trains different models per error class
        self.class_label = 0

        self.graph_matrix = True

        # configuration for baseline models
        self.top_frequency = True               # for baseline predictions
        self.baseline_per_problem = True
        self.complex_baseline = True

        # configuration for ablation study input features
        self.run_ablation = False    # [True, False]
        self.use_problem = True    # [True, False]
        self.use_reference = False  # [True, False]
        self.use_code = False       # [True, False]
        self.use_errorIDs = True    # [True, False]

        # transfer learning
        self.transfer_learning =  False
#[0.6, 0.59, 0.59, 0.58, 0.58, 0.57, 0.57, 0.56, 0.56, 0.55] HE-FL
#[0.5, 0.41, 0.34, 0.27, 0.41, 0.26, 0.32, 0.44, 0.27, 0.32] HE-BCE
#[0.5, 0.5, 0.5, 0.45, 0.36, 0.36, 0.38, 0.35, 0.3] OE-DB
        # threshold adjustment
        self.single_threshold = False
        self.dynamic =  True
        self.threshold_step = 0.005
        self.threshold_1 = 0.6
        self.threshold_2 = 0.58
        self.threshold_3 = 0.58
        self.threshold_4 = 0.56
        self.threshold_5 = 0.56
        self.threshold_6 = 0.55
        self.threshold_7 = 0.55
        self.threshold_8 = 0.54
       # self.threshold_9 = 0.56
       # self.threshold_10 = 0.55

        #  task C
        self.task_c = False    #learns to predict only the 9 errors OE

