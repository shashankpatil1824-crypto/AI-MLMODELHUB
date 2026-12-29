import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import (LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet)
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor, GradientBoostingClassifier, AdaBoostClassifier, AdaBoostRegressor)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB, BernoulliNB
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, DotProduct, WhiteKernel, Matern, RationalQuadratic, ExpSineSquared
from sklearn.metrics import accuracy_score, r2_score
import optuna

# 🎨 Set Terminal-Like Dark Theme
st.markdown(
    """
    <style>
        body {
            background-color: black;
            color: lime;
            font-family: 'Courier New', monospace;
        }
        .stApp {
            background-color: black;
        }
        .stTextInput, .stSelectbox, .stSlider, .stFileUploader {
            color: lime !important;
        }
        h1, h2, h3, h4, h5 {
            color: lime;
        }
        .css-1q8dd3e {
            color: lime !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title('💡 Comprehensive Hyperparameter Tuning Web App')
st.write("🔧 **Tune ML Models & Get Best Hyperparameters**")

st.markdown("---")

# File Upload
Data = st.file_uploader("📂 Upload CSV File", type='csv')

if Data is not None:
    Data = pd.read_csv(Data)

    if "Unnamed: 0" in Data.columns:
        Data.drop("Unnamed: 0", axis=1, inplace=True)

    st.write(f"📊 **Data Shape:** {Data.shape}")
    
    target = st.selectbox("🎯 Select Target Column", Data.columns)
    x = Data.drop(target, axis=1)
    y = Data[target]

    # Train-Test Split
    test_size = st.slider("📏 Test Size (%)", 1, 50)
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=test_size/100, random_state=42)

    st.write(f"🔹 **Training Data Shape:** {xtrain.shape}")
    st.write(f"🔹 **Testing Data Shape:** {xtest.shape}")

    st.markdown("---")
    
    # Choose Problem Type
    problem_type = st.sidebar.selectbox("⚡ Problem Type", ("Classification", "Regression"))

    # Model Selection
    def get_model(problem_type):
        clf = None

        if problem_type == "Classification":
            classification_model = st.sidebar.radio("📌 Choose Model", 
                                                    ["Logistic Regression", "Random Forest Classifier",
                                                     "Decision Tree Classifier", "Naive Bayes (Gaussian)",
                                                     "Support Vector Classifier", "K-Nearest Neighbors",
                                                     "Gradient Boosting Classifier", "AdaBoost Classifier",
                                                     "Linear Discriminant Analysis", "Quadratic Discriminant Analysis",
                                                     "Gaussian Process Classifier", "MLP Classifier"])
            
            if classification_model == "Logistic Regression":
                penalty = st.sidebar.selectbox("Penalty", ['l1', 'l2', 'elasticnet', 'none'])
                dual = st.sidebar.checkbox("Dual Formulation", False)
                tol = st.sidebar.slider("Tolerance for stopping criteria", 1e-6, 1e-2, 1e-4, format="%.6f")
                C = st.sidebar.slider("Inverse of Regularization Strength (C)", 0.001, 10.0, 1.0)
                fit_intercept = st.sidebar.checkbox("Fit Intercept", True)
                intercept_scaling = st.sidebar.slider("Intercept Scaling", 1, 10, 1)
                class_weight = st.sidebar.selectbox("Class Weight", [None, "balanced"])
                random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
                solver = st.sidebar.selectbox("Solver", ["lbfgs", "liblinear", "newton-cg", "sag", "saga"])
                max_iter = st.sidebar.slider("Max Iterations", 100, 1000, 100)
                multi_class = st.sidebar.selectbox("Multi-class Strategy", ["auto", "ovr", "multinomial"])
                verbose = st.sidebar.slider("Verbose Level", 0, 5, 0)
                warm_start = st.sidebar.checkbox("Warm Start", False)
                n_jobs = st.sidebar.slider("Number of Jobs", -1, 4, 1)
                l1_ratio = st.sidebar.slider("L1 Ratio (for elasticnet)", 0.0, 1.0, 0.5) if penalty == 'elasticnet' else None
                clf=LogisticRegression(penalty=penalty,dual=dual,tol=tol,C=C,fit_intercept=fit_intercept,intercept_scaling=intercept_scaling,class_weight=class_weight,random_state=random_state,solver=solver,max_iter=max_iter,multi_class=multi_class,verbose=verbose,warm_start=warm_start,n_jobs=n_jobs,l1_ratio=l1_ratio)

            elif classification_model == "Random Forest Classifier":
              
               n_estimators = st.sidebar.slider("Number of Trees (n_estimators)", 10, 500, 100)
               criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy", "log_loss"])
               max_depth = st.sidebar.slider("Max Depth", 1, 100, None)
               min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
               min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)
               min_weight_fraction_leaf = st.sidebar.slider("Min Weight Fraction Leaf", 0.0, 0.5, 0.0)
               max_features = st.sidebar.selectbox("Max Features", ["sqrt", "log2", None])
               max_leaf_nodes = st.sidebar.slider("Max Leaf Nodes", 2, 100, None)
               min_impurity_decrease = st.sidebar.slider("Min Impurity Decrease", 0.0, 0.5, 0.0)
               bootstrap = st.sidebar.checkbox("Bootstrap", True)
               oob_score = st.sidebar.checkbox("OOB Score", False)
               n_jobs = st.sidebar.slider("Number of Jobs", -1, 4, None)
               random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
               verbose = st.sidebar.slider("Verbose Level", 0, 5, 0)
               warm_start = st.sidebar.checkbox("Warm Start", False)
               class_weight = st.sidebar.selectbox("Class Weight", [None, "balanced", "balanced_subsample"])
               ccp_alpha = st.sidebar.slider("CCP Alpha", 0.0, 1.0, 0.0)
               max_samples = st.sidebar.slider("Max Samples", 0.0, 1.0, None)
               monotonic_cst = st.sidebar.text_input("Monotonic Constraints (monotonic_cst)", value=None)
        

               clf = RandomForestClassifier(n_estimators=n_estimators,criterion=criterion, max_features=max_features, max_depth=max_depth,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_leaf_nodes=max_leaf_nodes,min_impurity_decrease=min_impurity_decrease,bootstrap=bootstrap,oob_score=oob_score,ccp_alpha=ccp_alpha,max_samples=max_samples,monotonic_cst=monotonic_cst)

            elif classification_model == "Decision Tree Classifier":
                criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy", "log_loss"])
                splitter = st.sidebar.selectbox("Splitter", ["best", "random"])
                max_depth = st.sidebar.slider("Max Depth", 1, 100, None)
                min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
                min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)
                min_weight_fraction_leaf = st.sidebar.slider("Min Weight Fraction Leaf", 0.0, 0.5, 0.0)
                max_features = st.sidebar.selectbox("Max Features", [None, "auto", "sqrt", "log2"])
                random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
                max_leaf_nodes = st.sidebar.slider("Max Leaf Nodes", 2, 100, None)
                min_impurity_decrease = st.sidebar.slider("Min Impurity Decrease", 0.0, 0.5, 0.0)
                class_weight = st.sidebar.selectbox("Class Weight", [None, "balanced"])
                ccp_alpha = st.sidebar.slider("CCP Alpha", 0.0, 1.0, 0.0)
                monotonic_cst = st.sidebar.text_input("Monotonic Constraints (monotonic_cst)", value=None)
                clf=DecisionTreeClassifier(criterion=criterion,splitter=splitter,max_depth=max_depth,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_features=max_features,random_state=random_state,max_leaf_nodes=max_leaf_nodes,min_impurity_decrease=min_impurity_decrease,class_weight=class_weight,ccp_alpha=ccp_alpha,monotonic_cst=monotonic_cst)

            elif classification_model == "Naive Bayes (Gaussian)":
                priors = st.sidebar.text_input("Priors", value=None)
                var_smoothing = st.sidebar.number_input("Var Smoothing", min_value=1e-12, max_value=1e-6, value=1e-9, format="%.12f")
            
                clf = GaussianNB(priors=priors,var_smoothing=var_smoothing)

            elif classification_model == "Support Vector Classifier":
                kernel = st.sidebar.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid"])
                C = st.sidebar.number_input("C", 0.1, 10.0, step=0.1)
                degree = st.sidebar.slider("Degree", 1, 10, 3)
                gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])
                coef0 = st.sidebar.number_input("Coef0", value=0.0, step=0.1)
                shrinking = st.sidebar.checkbox("Shrinking", True)
                probability = st.sidebar.checkbox("Probability", False)
                tol = st.sidebar.number_input("Tolerance (tol)", min_value=1e-5, max_value=1e-2, value=0.001, step=1e-5)
                cache_size = st.sidebar.number_input("Cache Size", min_value=100, max_value=1000, value=200, step=50)
                class_weight = st.sidebar.selectbox("Class Weight", [None, "balanced"])
                verbose = st.sidebar.checkbox("Verbose", False)
                max_iter = st.sidebar.number_input("Max Iterations", value=-1, step=1)
                decision_function_shape = st.sidebar.selectbox("Decision Function Shape", ["ovr", "ovo"])
                break_ties = st.sidebar.checkbox("Break Ties", False)
                random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
                clf = SVC(kernel=kernel, C=C,degree=degree,gamma=gamma,coef0=coef0,shrinking=shrinking,probability=probability,cache_size=cache_size,decision_function_shape=decision_function_shape,break_ties=break_ties)

            elif classification_model == "K-Nearest Neighbors":
                n_neighbors = st.sidebar.slider("n_neighbors", 1, 50)
                weights = st.sidebar.selectbox("Weights", ["uniform", "distance"])
                algorithm = st.sidebar.selectbox("Algorithm", ["auto", "ball_tree", "kd_tree", "brute"])
                leaf_size = st.sidebar.slider("Leaf Size", 10, 100, 30)
                p = st.sidebar.slider("Power Parameter for Minkowski", 1, 5, 2)
                metric = st.sidebar.selectbox("Metric", ["minkowski", "euclidean", "manhattan", "chebyshev"])
                metric_params = st.sidebar.text_input("Metric Params", value=None)
                n_jobs = st.sidebar.number_input("Number of Jobs", value=None, step=1, format="%d")
                clf = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, algorithm=algorithm,leaf_size=leaf_size,p=p,metric=metric,metric_params=metric_params)

            elif classification_model == "Gradient Boosting Classifier":
                loss = st.sidebar.selectbox("Loss Function", ["log_loss", "exponential"])
                learning_rate = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.1)
                n_estimators = st.sidebar.slider("Number of Estimators", 50, 500, 100)
                subsample = st.sidebar.slider("Subsample", 0.1, 1.0, 1.0)
                criterion = st.sidebar.selectbox("Criterion", ["friedman_mse", "squared_error"])
                min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
                min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)
                min_weight_fraction_leaf = st.sidebar.slider("Min Weight Fraction Leaf", 0.0, 0.5, 0.0)
                max_depth = st.sidebar.slider("Max Depth", 1, 50, 3)
                min_impurity_decrease = st.sidebar.slider("Min Impurity Decrease", 0.0, 0.5, 0.0)
                random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
                max_features = st.sidebar.selectbox("Max Features", [None, "sqrt", "log2"])
                verbose = st.sidebar.slider("Verbose", 0, 5, 0)
                max_leaf_nodes = st.sidebar.slider("Max Leaf Nodes", 2, 100, None)
                warm_start = st.sidebar.checkbox("Warm Start", False)
                validation_fraction = st.sidebar.slider("Validation Fraction", 0.0, 0.5, 0.1)
                n_iter_no_change = st.sidebar.number_input("N Iter No Change", value=None, step=1, format="%d")
                tol = st.sidebar.slider("Tolerance", 0.0001, 0.01, 0.0001)
                ccp_alpha = st.sidebar.slider("CCP Alpha", 0.0, 1.0, 0.0)
                clf = GradientBoostingClassifier(loss=loss,learning_rate=learning_rate,n_estimators=n_estimators,subsample=subsample,criterion=criterion,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_depth=max_depth,min_impurity_decrease=min_impurity_decrease,random_state=random_state,max_features=max_features,verbose=verbose,max_leaf_nodes=max_leaf_nodes,warm_start=warm_start,validation_fraction=validation_fraction,n_iter_no_change=n_iter_no_change,tol=tol,ccp_alpha=ccp_alpha)

            elif classification_model == "AdaBoost Classifier":
                estimator = st.sidebar.selectbox("Base Estimator", [None, "Decision Tree"])
                n_estimators = st.sidebar.slider("Number of Estimators", 50, 500, 50)
                learning_rate = st.sidebar.slider("Learning Rate", 0.01, 2.0, 1.0)
                algorithm = st.sidebar.selectbox("Algorithm", ["SAMME", "SAMME.R"])
                random_state = st.sidebar.number_input("Random State", value=None, step=1, format="%d")
                clf = AdaBoostClassifier(estimator=estimator,n_estimators=n_estimators, learning_rate=learning_rate,algorithm=algorithm,random_state=random_state)

            elif classification_model == "Linear Discriminant Analysis":
                priors = st.sidebar.text_area("Priors (comma-separated)", "None")
                priors = None if priors.lower() == "none" else [float(p) for p in priors.split(",")]
                solver = st.sidebar.selectbox("Solver", ["svd", "lsqr", "eigen"])
                shrinkage = st.sidebar.selectbox("Shrinkage", [None, "auto", 0.1, 0.5, 1.0])
                n_components = st.sidebar.number_input("Number of Components", min_value=1, max_value=min(x.shape[1], len(set(y)) - 1), step=1, value=None)
                store_covariance = st.sidebar.checkbox("Store Covariance", value=False)
                tol = st.sidebar.number_input("Tolerance", min_value=0.0001, max_value=0.1, step=0.0001, value=0.0001, format="%f")
                covariance_estimator = st.sidebar.selectbox("Covariance Estimator", [None, "LedoitWolf", "OAS"])
                clf = LinearDiscriminantAnalysis(priors=priors,solver=solver,shrinkage=shrinkage,n_components=n_components,store_covariance=store_covariance,tol=tol,covariance_estimator=covariance_estimator)

            elif classification_model == "Quadratic Discriminant Analysis":
                priors = st.sidebar.text_area("Priors (comma-separated)", "None")
                priors = None if priors.lower() == "none" else [float(p) for p in priors.split(",")]
                reg_param = st.sidebar.number_input("Regularization Parameter", min_value=0.0, max_value=1.0, step=0.01, value=0.0)
                store_covariance = st.sidebar.checkbox("Store Covariance", value=False)
                tol = st.sidebar.number_input("Tolerance", min_value=0.0001, max_value=0.1, step=0.0001, value=0.0001, format="%f")
                clf = QuadraticDiscriminantAnalysis(priors=priors,reg_param=reg_param,store_covariance=store_covariance,tol=tol)

            elif classification_model == "Gaussian Process Classifier":
                kernel = st.sidebar.selectbox("Select Kernel", ["RBF", "ConstantKernel", "DotProduct", "WhiteKernel"])
                if kernel == "RBF":
                     kernel = RBF()
                elif kernel == "ConstantKernel":
                     kernel = C(1.0)
                elif kernel == "DotProduct":
                     kernel = DotProduct()
                else:
                     kernel = WhiteKernel()
                optimizer = st.sidebar.selectbox("Optimizer", ["fmin_l_bfgs_b", None])
                n_restarts_optimizer = st.sidebar.slider("Number of Restarts for Optimizer", 0, 10, 0)
                max_iter_predict = st.sidebar.slider("Max Iterations for Prediction", 1, 1000, 100)
                warm_start = st.sidebar.checkbox("Warm Start", value=False) 
                clf=GaussianProcessClassifier(kernel=kernel,optimizer=optimizer,n_restarts_optimizer=n_restarts_optimizer,max_iter_predict=max_iter_predict,warm_start=warm_start)    
                
            elif classification_model == "MLP Classifier":
                hidden_layer_sizes = st.sidebar.text_input("Hidden Layer Sizes (comma-separated)", "100")
                hidden_layer_sizes = tuple(map(int, hidden_layer_sizes.split(",")))
                activation = st.sidebar.selectbox("Activation Function", ["identity", "logistic", "tanh", "relu"])
                solver = st.sidebar.selectbox("Solver", ["lbfgs", "sgd", "adam"])
                alpha = st.sidebar.number_input("Alpha", min_value=0.00001, max_value=1.0, step=0.00001, value=0.0001)
                batch_size = st.sidebar.text_input("Batch Size", "auto")
                learning_rate = st.sidebar.selectbox("Learning Rate", ["constant", "invscaling", "adaptive"])
                learning_rate_init = st.sidebar.number_input("Initial Learning Rate", min_value=0.00001, max_value=1.0, step=0.00001, value=0.001)
                power_t = st.sidebar.number_input("Power T", min_value=0.0, max_value=1.0, step=0.01, value=0.5)
                max_iter = st.sidebar.number_input("Max Iterations", min_value=100, max_value=1000, step=10, value=200)
                shuffle = st.sidebar.checkbox("Shuffle Data", value=True)
                tol = st.sidebar.number_input("Tolerance", min_value=0.00001, max_value=1.0, step=0.00001, value=0.0001)
                momentum = st.sidebar.number_input("Momentum", min_value=0.0, max_value=1.0, step=0.01, value=0.9)
                nesterovs_momentum = st.sidebar.checkbox("Use Nesterov's Momentum", value=True)
                early_stopping = st.sidebar.checkbox("Early Stopping", value=False)
                validation_fraction = st.sidebar.number_input("Validation Fraction", min_value=0.0, max_value=1.0, step=0.01, value=0.1)
                beta_1 = st.sidebar.number_input("Beta 1", min_value=0.0, max_value=1.0, step=0.01, value=0.9)
                beta_2 = st.sidebar.number_input("Beta 2", min_value=0.0, max_value=1.0, step=0.01, value=0.999)
                epsilon = st.sidebar.number_input("Epsilon", min_value=1e-10, max_value=1e-5, step=1e-10, value=1e-08)
                n_iter_no_change = st.sidebar.number_input("Number of Iterations Without Change", min_value=1, max_value=100, step=1, value=10)
                max_fun = st.sidebar.number_input("Max Function Evaluations", min_value=1000, max_value=20000, step=1000, value=15000)
                clf = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes,activation=activation,solver=solver,alpha=alpha,batch_size=batch_size,learning_rate=learning_rate,learning_rate_init=learning_rate_init,power_t=power_t,max_iter=max_iter,shuffle=shuffle,tol=tol,momentum=momentum,nesterovs_momentum=nesterovs_momentum,early_stopping=early_stopping,validation_fraction=validation_fraction,beta_1=beta_1,beta_2=beta_2,epsilon=epsilon,n_iter_no_change=n_iter_no_change,max_fun=max_fun)

        else:
            regression_model = st.sidebar.radio("📌 Choose Model", 
                                                ["Linear Regression", "Random Forest Regressor",
                                                 "Decision Tree Regressor", "Support Vector Regressor",
                                                 "Gradient Boosting Regressor", "AdaBoost Regressor",
                                                 "K-Nearest Neighbors", "MLP Regressor", "Gaussian Process Regressor"])
            
            if regression_model == "Linear Regression":
                fit_intercept = st.sidebar.checkbox("Fit Intercept", value=True)
                copy_X = st.sidebar.checkbox("Copy X", value=True)
                positive = st.sidebar.checkbox("Force Positive Coefficients", value=False)
                clf = LinearRegression(fit_intercept=fit_intercept,copy_X=copy_X,positive=positive)

            elif regression_model == "Random Forest Regressor":
                n_estimators = st.sidebar.number_input("Number of Estimators", min_value=10, max_value=500, step=10, value=100)
                criterion = st.sidebar.selectbox("Criterion", ["squared_error", "absolute_error", "friedman_mse", "poisson"])
                max_depth = st.sidebar.number_input("Max Depth", min_value=1, max_value=100)
                min_samples_split = st.sidebar.number_input("Min Samples Split", min_value=2, max_value=10, step=1, value=2)
                min_samples_leaf = st.sidebar.number_input("Min Samples Leaf", min_value=1, max_value=10, step=1, value=1)
                min_weight_fraction_leaf = st.sidebar.number_input("Min Weight Fraction Leaf", min_value=0.0, max_value=0.5, step=0.01, value=0.0)
                max_features = st.sidebar.selectbox("Max Features", ["auto", "sqrt", "log2", 1.0, None])
                max_leaf_nodes = st.sidebar.number_input("Max Leaf Nodes", min_value=2, max_value=100, step=1)
                min_impurity_decrease = st.sidebar.number_input("Min Impurity Decrease", min_value=0.0, max_value=0.5, step=0.01, value=0.0)
                bootstrap = st.sidebar.checkbox("Bootstrap", value=True)
                oob_score = st.sidebar.checkbox("OOB Score", value=False)
                n_jobs = st.sidebar.number_input("Number of Jobs", min_value=-1, max_value=10, step=1, value=None)
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=100, step=1, value=None)
                verbose = st.sidebar.number_input("Verbose", min_value=0, max_value=10, step=1, value=0)
                warm_start = st.sidebar.checkbox("Warm Start", value=False)
                ccp_alpha = st.sidebar.number_input("CCP Alpha", min_value=0.0, max_value=1.0, step=0.01, value=0.0)
                max_samples = st.sidebar.number_input("Max Samples", min_value=0.0, max_value=1.0, step=0.01, value=None)
                monotonic_cst = st.sidebar.text_input("Monotonic Constraints", value=None)
                clf=RandomForestRegressor(n_estimators=n_estimators,criterion=criterion,max_depth=max_depth,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_features=max_features,max_leaf_nodes=max_leaf_nodes,min_impurity_decrease=min_impurity_decrease,bootstrap=bootstrap,oob_score=oob_score,n_jobs=n_jobs,random_state=random_state,verbose=verbose,warm_start=warm_start,ccp_alpha=ccp_alpha,max_samples=max_samples,monotonic_cst=monotonic_cst)

            elif regression_model == "Decision Tree Regressor":
                max_depth = st.sidebar.slider("max_depth", 1, 100)
                criterion = st.sidebar.selectbox("Criterion", ["squared_error", "friedman_mse", "absolute_error", "poisson"])
                splitter = st.sidebar.selectbox("Splitter", ["best", "random"])
                min_samples_split = st.sidebar.number_input("Min Samples Split", min_value=2, max_value=10, step=1, value=2)
                min_samples_leaf = st.sidebar.number_input("Min Samples Leaf", min_value=1, max_value=10, step=1, value=1)
                min_weight_fraction_leaf = st.sidebar.number_input("Min Weight Fraction Leaf", min_value=0.0, max_value=0.5, step=0.01, value=0.0)
                max_features = st.sidebar.selectbox("Max Features", [None, "auto", "sqrt", "log2"])
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=100, step=1, value=None)
                max_leaf_nodes = st.sidebar.number_input("Max Leaf Nodes", min_value=2, max_value=100, step=1, value=None)
                min_impurity_decrease = st.sidebar.number_input("Min Impurity Decrease", min_value=0.0, max_value=0.5, step=0.01, value=0.0)
                ccp_alpha = st.sidebar.number_input("CCP Alpha", min_value=0.0, max_value=1.0, step=0.01, value=0.0)
                monotonic_cst = st.sidebar.text_input("Monotonic Constraints", value=None)
                clf = DecisionTreeRegressor(max_depth=max_depth, criterion=criterion, splitter=splitter,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_features=max_features,random_state=random_state,max_leaf_nodes=max_leaf_nodes,min_impurity_decrease=min_impurity_decrease,ccp_alpha=ccp_alpha,monotonic_cst=monotonic_cst)

            elif regression_model == "Support Vector Regressor":
                kernel = st.sidebar.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid", "precomputed"])
                degree = st.sidebar.slider("Degree", 1, 5, 3)
                gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])
                coef0 = st.sidebar.number_input("Coef0", min_value=0.0, max_value=1.0, step=0.1, value=0.0)
                tol = st.sidebar.number_input("Tolerance", min_value=0.0001, max_value=1.0, step=0.0001, value=0.001)
                C = st.sidebar.number_input("C", min_value=0.1, max_value=100.0, step=0.1, value=1.0)
                epsilon = st.sidebar.number_input("Epsilon", min_value=0.0, max_value=1.0, step=0.1, value=0.1)
                shrinking = st.sidebar.checkbox("Shrinking", value=True)
                cache_size = st.sidebar.number_input("Cache Size (MB)", min_value=100, max_value=1000, step=100, value=200)
                verbose = st.sidebar.checkbox("Verbose", value=False)
                max_iter = st.sidebar.number_input("Max Iterations", min_value=-1, max_value=1000, step=10, value=-1)
                clf = SVR(kernel=kernel,degree=degree,gamma=gamma,coef0=coef0,tol=tol,C=C,epsilon=epsilon,shrinking=shrinkage,cache_size=cache_size,verbose=verbose,max_iter=max_iter)

            elif regression_model == "Gradient Boosting Regressor":
                loss = st.sidebar.selectbox("Loss Function", ["squared_error", "absolute_error", "huber", "quantile"], index=0)
                learning_rate = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.1)
                n_estimators = st.sidebar.slider("Number of Trees (n_estimators)", 50, 500, 100)
                subsample = st.sidebar.slider("Subsample", 0.1, 1.0, 1.0)
                criterion = st.sidebar.selectbox("Criterion", ["friedman_mse", "mse", "mae"], index=0)
                min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
                min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)
                min_weight_fraction_leaf = st.sidebar.slider("Min Weight Fraction Leaf", 0.0, 1.0, 0.0)
                max_depth = st.sidebar.slider("Max Depth of Trees", 1, 10, 3)
                min_impurity_decrease = st.sidebar.slider("Min Impurity Decrease", 0.0, 0.1, 0.0)
                init = st.sidebar.selectbox("Init", [None, "zero", "mean"], index=0)
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=1000, step=1, value=42)
                max_features = st.sidebar.selectbox("Max Features", ["auto", "sqrt", "log2", None])
                alpha = st.sidebar.slider("Alpha (for quantile loss)", 0.01, 1.0, 0.9)
                verbose = st.sidebar.slider("Verbose", 0, 10, 0)
                max_leaf_nodes = st.sidebar.slider("Max Leaf Nodes", 2, 100, 31)
                warm_start = st.sidebar.checkbox("Warm Start", value=False)
                validation_fraction = st.sidebar.slider("Validation Fraction", 0.1, 1.0, 0.1)
                n_iter_no_change = st.sidebar.slider("Number of Iterations with No Change", 0, 100, 10)
                tol = st.sidebar.slider("Tolerance for Early Stopping", 0.0001, 0.1, 0.0001)
                ccp_alpha = st.sidebar.slider("Complexity Parameter (ccp_alpha)", 0.0, 0.1, 0.0)
                clf= GradientBoostingRegressor(loss=loss,learning_rate=learning_rate,n_estimators=n_estimators,subsample=subsample,criterion=criterion,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,min_weight_fraction_leaf=min_weight_fraction_leaf,max_depth=max_depth,min_impurity_decrease=min_impurity_decrease,alpha=alpha,verbose=verbose,max_leaf_nodes=max_leaf_nodes,warm_start=warm_start,validation_fraction=validation_fraction,n_iter_no_change=n_iter_no_change,tol=tol,ccp_alpha=ccp_alpha)

            elif regression_model == "AdaBoost Regressor":
                estimator = st.sidebar.selectbox("Choose Base Estimator", options=["DecisionTree", "SVR"])
                n_estimators = st.sidebar.slider("Number of Estimators", min_value=10, max_value=200, value=50)
                learning_rate = st.sidebar.slider("Learning Rate", min_value=0.01, max_value=2.0, value=1.0)
                loss = st.sidebar.selectbox("Loss Function", options=["linear", "square", "exponential"], index=0)
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=1000, value=42)


                if estimator == "DecisionTree":
                    base_estimator = DecisionTreeRegressor(max_depth=3)
                else:
    
                    base_estimator = SVR(kernel='rbf')
                clf = AdaBoostRegressor(estimator=base_estimator,n_estimators=n_estimators, learning_rate=learning_rate,loss=loss,random_state=random_state)

            elif regression_model == "K-Nearest Neighbors":
                n_neighbors = st.sidebar.slider("Number of Neighbors (n_neighbors)", min_value=1, max_value=20, value=5)
                weights = st.sidebar.selectbox("Weights", options=["uniform", "distance"], index=0)
                algorithm = st.sidebar.selectbox("Algorithm", options=["auto", "ball_tree", "kd_tree", "brute"], index=0)
                leaf_size = st.sidebar.slider("Leaf Size", min_value=10, max_value=100, value=30)
                p = st.sidebar.slider("Power Parameter (p)", min_value=1, max_value=5, value=2)
                metric = st.sidebar.selectbox("Distance Metric", options=["minkowski", "euclidean", "manhattan", "chebyshev"], index=0)
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=1000, value=42)

                clf = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, algorithm=algorithm,leaf_size=leaf_size,p=p,metric=metric,random_state=random_state)

            elif regression_model == "MLP Regressor":
                hidden_layer_sizes = st.sidebar.text_input("Hidden Layer Sizes (comma-separated)", "100")
                hidden_layer_sizes = tuple(map(int, hidden_layer_sizes.split(",")))
                activation = st.sidebar.selectbox("Activation Function", ["identity", "logistic", "tanh", "relu"])
                solver = st.sidebar.selectbox("Solver", ["lbfgs", "sgd", "adam"])
                alpha = st.sidebar.number_input("Alpha", min_value=0.00001, max_value=1.0, step=0.00001, value=0.0001)
                batch_size = st.sidebar.text_input("Batch Size", "auto")
                learning_rate = st.sidebar.selectbox("Learning Rate", ["constant", "invscaling", "adaptive"])
                learning_rate_init = st.sidebar.number_input("Initial Learning Rate", min_value=0.00001, max_value=1.0, step=0.00001, value=0.001)
                power_t = st.sidebar.number_input("Power T", min_value=0.0, max_value=1.0, step=0.01, value=0.5)
                max_iter = st.sidebar.number_input("Max Iterations", min_value=100, max_value=1000, step=10, value=200)
                shuffle = st.sidebar.checkbox("Shuffle Data", value=True)
                tol = st.sidebar.number_input("Tolerance", min_value=0.00001, max_value=1.0, step=0.00001, value=0.0001)
                momentum = st.sidebar.number_input("Momentum", min_value=0.0, max_value=1.0, step=0.01, value=0.9)
                nesterovs_momentum = st.sidebar.checkbox("Use Nesterov's Momentum", value=True)
                early_stopping = st.sidebar.checkbox("Early Stopping", value=False)
                validation_fraction = st.sidebar.number_input("Validation Fraction", min_value=0.0, max_value=1.0, step=0.01, value=0.1)
                beta_1 = st.sidebar.number_input("Beta 1", min_value=0.0, max_value=1.0, step=0.01, value=0.9)
                beta_2 = st.sidebar.number_input("Beta 2", min_value=0.0, max_value=1.0, step=0.01, value=0.999)
                epsilon = st.sidebar.number_input("Epsilon", min_value=1e-10, max_value=1e-5, step=1e-10, value=1e-08)
                n_iter_no_change = st.sidebar.number_input("Number of Iterations Without Change", min_value=1, max_value=100, step=1, value=10)
                max_fun = st.sidebar.number_input("Max Function Evaluations", min_value=1000, max_value=20000, step=1000, value=15000)

                clf = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,activation=activation,solver=solver,alpha=alpha,batch_size=batch_size,learning_rate=learning_rate,learning_rate_init=learning_rate_init,power_t=power_t,max_iter=max_iter,shuffle=shuffle,random_state=random_state,tol=tol,verbose=verbose,warm_start=warm_start,momentum=momentum,nesterovs_momentum=nesterovs_momentum,early_stopping=early_stopping,validation_fraction=validation_fraction,beta_1=beta_1,beta_2=beta_2,epsilon=epsilon,n_iter_no_change=n_iter_no_change,max_fun=max_fun)

            elif regression_model == "Gaussian Process Regressor":
                alpha = st.sidebar.slider("Alpha (Noise level)", min_value=1e-12, max_value=1e-1, value=1e-10)
                optimizer = st.sidebar.selectbox("Optimizer", options=["fmin_l_bfgs_b", "sgd"], index=0)
                n_restarts_optimizer = st.sidebar.slider("Number of Restarts for Optimizer", min_value=0, max_value=10, value=0)
                normalize_y = st.sidebar.checkbox("Normalize Y", value=False)
                copy_X_train = st.sidebar.checkbox("Copy X Train", value=True)
                random_state = st.sidebar.number_input("Random State", min_value=0, max_value=1000, value=42)

                clf = GaussianProcessRegressor(alpha=alpha,optimizer=optimizer,n_restarts_optimizer=n_restarts_optimizer,normalize_y=normalize_y,copy_X_train=copy_X_train,random_state=random_state)

        return clf
    
    def objective(trial, model_type, xtrain, ytrain):
        if model_type == "Gaussian Process Regressor":
            # Hyperparameter suggestions for GPR
            pass
        elif model_type == "Random Forest Regressor":
            # Hyperparameter suggestions for Random Forest
            pass
        elif model_type == "Linear Regression":
            # Hyperparameters for Linear Regression
            pass
        model.fit(xtrain, ytrain)
        return model.score(xtrain, ytrain)

    model = get_model(problem_type)

    

    # Train and Evaluate Model
    if st.button("🚀 Train Model"):
        model.fit(xtrain, ytrain)
        ypred = model.predict(xtest)

        st.markdown("---")
        st.subheader("🔍 Results:")

        if problem_type == "Classification":
            accuracy = accuracy_score(ytest, ypred)
            st.write(f"✅ **Training Accuracy:** {model.score(xtrain, ytrain):.4f}")
            st.write(f"✅ **Testing Accuracy:** {accuracy:.4f}")

        else:
            r2 = r2_score(ytest, ypred)
            st.write(f"✅ **Training R² Score:** {model.score(xtrain, ytrain):.4f}")
            st.write(f"✅ **Testing R² Score:** {r2:.4f}")

        st.success("🎉 Model Training Completed!")

        if st.button("🧪 Find Best Parameters"):
            study = optuna.create_study(direction="maximize")
            study.optimize(lambda trial: objective(trial, problem_type, xtrain, ytrain), n_trials=50)
            st.subheader("🔧 Best Hyperparameters:")
            st.write(study.best_params)
            st.write(f"🎯 Best Score: {study.best_value:.4f}")
            st.subheader("📜 Optuna Code:")

else:
    st.warning("⚠️ Please upload a CSV file.")
