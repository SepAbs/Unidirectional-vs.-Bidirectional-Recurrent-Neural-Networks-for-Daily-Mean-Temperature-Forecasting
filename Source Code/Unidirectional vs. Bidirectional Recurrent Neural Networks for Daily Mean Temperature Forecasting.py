from matplotlib.pyplot import figure, ion, legend, plot, savefig, scatter, show, style, subplot, subplots, title, xlabel, ylabel
from numpy import abs, array, concatenate, mean, nan, number, sqrt, square
from numpy.random import normal, uniform
from pandas import concat, DataFrame, read_csv, to_datetime
from plotly.express import box, line, scatter
from prophet.plot import plot_components_plotly, plot_plotly
from scipy.stats import zscore
from seaborn import heatmap, lineplot
from sklearn.metrics import explained_variance_score, mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.layers import Activation, Add, Bidirectional, Conv1D, Dense, Embedding, Flatten, GlobalAveragePooling1D, GRU, Input, Lambda, LayerNormalization, LSTM, MultiHeadAttention, Reshape, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import Model as KerasModel
from tensorflow.keras.optimizers import Adam
from warnings import filterwarnings
filterwarnings("ignore")

# Prepare the data for time series prediction
def datasetCreator(dataFrame, timeStep = 10):
    Iterations, X, y = range(len(dataFrame) - timeStep), [], []
    for Iteration in Iterations:
        Constant = Iteration + timeStep
        X.append(dataFrame[Iteration : Constant, :])
        y.append(dataFrame[Constant, 0])
    return array(X), array(y)

# ARIMA / ARIMAX order selection using training AIC
def selectSARIMAXOrder(Endog, DifferenceOrder, Exog = None, Label = "ARIMA"):
    Candidates = []
    for P in range(3):
        for Q in range(3):
            Order = (P, DifferenceOrder, Q)
            try:
                Model = SARIMAX(endog = Endog, enforce_invertibility = False, enforce_stationarity = False, exog = Exog, order = Order)
                CandidateHistory = Model.fit(disp = False)
                Converged = CandidateHistory.mle_retvals.get("converged", True)
                Candidates.append((CandidateHistory.aic, Order, CandidateHistory, Converged))

            except Exception as Error:
                print(f"{Label} {Order} failed: {Error}")

    if not Candidates:
        raise RuntimeError(f"No {Label} model could be fitted.")

    ConvergedCandidates = [Candidate for Candidate in Candidates if Candidate[3]]

    # Prefer converged models; use the lowest-AIC candidate otherwise
    Candidates = ConvergedCandidates if ConvergedCandidates else Candidates

    BestAIC, BestOrder, BestHistory, Converged = min(Candidates, key = lambda Candidate: Candidate[0])
    """
    print(f"\n{Label} selected order: {BestOrder}")
    print(f"{Label} training AIC: {BestAIC:.4f}")
    print(f"{Label} optimization converged: {Converged}")
    """
    return BestOrder, BestHistory

# Time-series data augmentation
def Augmentation(X, y, Copies = 3, noiseStd = 0.03):
    AugmentedX, AugmentedY = [X], [y]

    for Copy in range(Copies):
        # Jittering
        AugmentedX.append(X + normal(0, noiseStd, X.shape))
        AugmentedY.append(y.copy())

    return concatenate(AugmentedX), concatenate(AugmentedY)

# A class for plotting evaluation of model's performance on test set epoch by epoch
class TestCallback(Callback):
    def __init__(self):
        self.loss, self.mae = [], []

    def on_epoch_end(self, epoch, logs = {}):
        Loss, MAE = self.model.evaluate(X_test, y_test, verbose = OFF)
        self.loss.append(Loss)
        self.mae.append(MAE)
        # print(f"Testing loss: {Loss}, Accuracy: {accuracy}")
        
# Loading dataset
Train, Test, Scaler, Models, ReLU, Tanh, Linear, Date, Target, Humidity, windSpeed, meanPressure, lossFunction, Time, Loss, validationLoss, modelName, Units, Output, Metric, learningRate, Epochs, batchSize, Legends, Location, XLabel, YLabel, Blue, Green, Red, Transformer, figureSize, DPI, timeStep, OFF, EVSs, MAEs, MAPEs, MaxAEs, MedAEs, MSEs, R2Scores, RMSEs = read_csv("Daily Delhi Climate Train.csv"), read_csv("Daily Delhi Climate Test.csv"), StandardScaler(), {SimpleRNN: "RNN", LSTM: "LSTM", GRU: "GRU"}, "relu", "tanh", "linear", "date", "meantemp", "humidity", "wind_speed", "meanpressure", "mean_squared_error", "Time", "loss", "val_loss", "VAR", 32, 1, ["mae"], 0.0001, 75, 16, ["Train Loss", "Validation Loss", "Test Loss"], "upper right", "Epochs", "Loss", "blue", "green", "red", "Transformer",(13, 5), 1200, 10, 0, {}, {}, {}, {}, {}, {}, {}, {}
rangeEpochs = range(Epochs)
print(f"{Train.head()}\n\n{Train.describe()}\n\n{Train.info()}")

# The Correlation Matrix
figure(figsize = figureSize)
ion()
heatmap(Train.select_dtypes(include = [number]).corr(), cmap = "coolwarm", annot = True)
title("Correlation Matrix")
show()
"""
#Mean Temperature
line(Train, x = Date, y = Target, title = "Mean Temperature in Delhi Over the Years").show()

#Humidity
line(Train, x = Date, y = Humidity, title = "Humidity in Delhi Over the Years").show()

#Wind speed
line(Train, x = Date, y = windSpeed, title = "Wind Speed in Delhi Over the Years").show()

#Wind speed
line(Train, x = Date, y = meanPressure, title = "Mean Pressure in Delhi Over the Years").show()
"""
Split = int(len(Train) * 0.8) # Validation Split

Train, Validation = Train.iloc[:Split], Train.iloc[Split:]

Train.loc[abs(zscore(Train[windSpeed])) >= 3, windSpeed] = nan

# Fill missing values (if any)
Train.ffill(inplace = True)

# Wind speed (outliers are removed)
#line(Train, x = Date, y = windSpeed, title = "Wind Speed in Delhi Over the Years (Outliers are handled.)").show()

# Dropping (removing) useless features for modeling from both train and test dataframes
Train, Validation, Test = Train.drop([Date, meanPressure], axis = 1), Validation.drop([Date, meanPressure], axis = 1), Test.drop([Date, meanPressure], axis = 1)

# Handle missing values in test data
Combined = concat([Train.tail(1), Test]).ffill()
Test = Combined.iloc[1:]

# Adding historical observations to validation and test data
validationData, testData = concat([Train.tail(timeStep), Validation], ignore_index = True), concat([Validation.tail(timeStep), Test], ignore_index = True)

X_train, y_train = datasetCreator(Scaler.fit_transform(Train))
X_validation, y_validation = datasetCreator(Scaler.transform(validationData))
X_test, y_test = datasetCreator(Scaler.transform(testData))
#y_validation, y_test = y_validation.flatten(), y_test.flatten()

# Common scaled data
ScaledTrain, ScaledValidation, ScaledTest, TargetIndex = DataFrame(Scaler.transform(Train), columns = Train.columns), Scaler.transform(Validation), Scaler.transform(Test), Train.columns.get_loc(Target)

# Keeping one-dimensional targets for statistical models
if y_test.ndim != 1:
    raise ValueError("Keep y_test one-dimensional for statistical model evaluation.")

if len(y_test) != len(Test):
    raise ValueError("y_test and Test do not have matching observations.")

# VAR-based Regressor
VARADF = {}
for Feature in Train.columns:
    VARADF[Feature] = adfuller(array(ScaledTrain[Feature], dtype = float), autolag = "AIC")[1]
    #print(f"{Feature} ADF p-value: {VARADF[Feature]:.6f}")

VARTrain, DifferencedVAR = ScaledTrain.copy(), {}

for Feature in Train.columns:
    DifferencedVAR[Feature] = VARADF[Feature] > 0.05
    
    if DifferencedVAR[Feature]:
        VARTrain[Feature] = VARTrain[Feature].diff()
        #print(f"{Feature}: first differencing applied.")
        
        DifferencedADF = adfuller(array(VARTrain[Feature].dropna(), dtype = float), autolag = "AIC")[1]
        #print(f"{Feature} differenced ADF p-value: {DifferencedADF:.6f}")

        #if DifferencedADF > 0.05:
            #print(f"Warning: {Feature} may remain non-stationary.")

VARTrain = VARTrain.dropna()
VARModel = VAR(VARTrain)

LagSelection = VARModel.select_order(maxlags = timeStep, trend="c")
#print(LagSelection.summary())

SelectedVARLag = LagSelection.selected_orders["aic"]

if SelectedVARLag is None or SelectedVARLag < 1:
    SelectedVARLag = 1

#print(f"\nSelected VAR lag order: {SelectedVARLag}")

VARHistory = VARModel.fit(maxlags = SelectedVARLag, ic = None, trend = "c")

#print(VARHistory.summary())

Observations, HistoryData, PreviousLevel, DifferencedMask, Predictions = concatenate([ScaledValidation, ScaledTest]), VARTrain.to_numpy(), ScaledTrain.to_numpy()[-1].copy(), array([DifferencedVAR[Feature] for Feature in Train.columns]), []

for Observation in Observations:
    Prediction = VARHistory.forecast(HistoryData[-VARHistory.k_ar:], steps = 1)[0]

    if DifferencedVAR[Target]:
        PredictedTarget = (PreviousLevel[TargetIndex] + Prediction[TargetIndex])
        
    else:
        PredictedTarget = Prediction[TargetIndex]

    Predictions.append(PredictedTarget)

    TransformedObservation = Observation.copy()
    TransformedObservation[DifferencedMask] = (Observation[DifferencedMask] - PreviousLevel[DifferencedMask])

    HistoryData = concatenate([HistoryData, TransformedObservation.reshape(1, -1)])

    # Updating the previous actual observation
    PreviousLevel = Observation.copy()

y_pred = array(Predictions[-len(Test):], dtype = float)

"""
# VAR residual whiteness test
VARWhiteness = VARHistory.test_whiteness(nlags=max(12, VARHistory.k_ar + 1), signif=0.05)

print("\nVAR residual whiteness test:")
print(VARWhiteness.summary())

# VAR residual normality test
VARNormality = VARHistory.test_normality(signif=0.05)

print("\nVAR residual normality test:")
print(VARNormality.summary())
"""

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# ARIMA-based Regressor
TargetADF, DifferencedTargetADF, modelName = adfuller(array(Train[Target], dtype = float), autolag = "AIC")[1], adfuller(array(Train[Target].diff().dropna(), dtype = float), autolag = "AIC")[1], "ARIMA"
DifferenceOrder = 0 if TargetADF <= 0.05 else 1

"""
print("\nARIMA stationarity analysis:")
print(f"Original target ADF p-value: {TargetADF:.6f}")
print(f"First-differenced target ADF p-value: {DifferencedTargetADF:.6f}")
print(f"Selected differencing order: {DifferenceOrder}")

if DifferenceOrder == 1 and DifferencedTargetADF > 0.05:
    print("Warning: First differencing has not established stationarity.")
"""

BestOrder, ARIMAHistory = selectSARIMAXOrder(Endog = ScaledTrain[Target].to_numpy(), DifferenceOrder = DifferenceOrder, Label = modelName)

FutureTarget = concatenate([ScaledValidation[:, TargetIndex], ScaledTest[:, TargetIndex]])

ARIMAFuture = ARIMAHistory.append(endog = FutureTarget, refit = False)

y_pred = array(ARIMAFuture.fittedvalues[-len(Test):], dtype = float)

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# ARIMAX-based Regressor
fullData, modelName = concat([Train, Validation, Test], ignore_index=True), "ARIMAX"

FullScaledData = DataFrame(Scaler.transform(fullData), columns = fullData.columns)

ExogBase = {}
for Feature in [Humidity, windSpeed]:
    FeatureADF = adfuller(array(ScaledTrain[Feature], dtype = float), autolag = "AIC")[1]
    #print(f"\n{Feature} ADF p-value: {FeatureADF:.6f}")

    if FeatureADF > 0.05:
        #print(f"{Feature}: applying first differencing.")

        ExogBase[Feature] = FullScaledData[Feature].diff()

        DifferencedADF = adfuller(array(Train[Feature].diff().dropna(), dtype = float), autolag = "AIC")[1]
        #print(f"{Feature} differenced ADF p-value: {DifferencedADF:.6f}")

        #if DifferencedADF > 0.05:
            #print(f"Warning: {Feature} may remain non-stationary.")

    else:
        ExogBase[Feature] = FullScaledData[Feature]

Exog = {}
for Lag in range(1, timeStep + 1):
    for Feature in [Humidity, windSpeed]:
        Exog[f"{Feature}_lag{Lag}"] = ExogBase[Feature].shift(Lag)

Exog = DataFrame(Exog, index = FullScaledData.index)

ValidExogTraining = Exog.iloc[:Split].dropna()
if ValidExogTraining.empty:
    raise ValueError("No complete training observations available for ARIMAX.")

ARIMAXStart = max(timeStep, int(ValidExogTraining.index[0]))

#print(f"\nARIMAX starting observation: {ARIMAXStart}")

BestARIMAXOrder, ARIMAXHistory = selectSARIMAXOrder(Endog = FullScaledData.loc[ARIMAXStart:Split - 1, Target].to_numpy(), Exog = Exog.iloc[ARIMAXStart:Split].to_numpy(), DifferenceOrder = DifferenceOrder, Label = modelName)

ARIMAXFuture = ARIMAXHistory.append(endog = FullScaledData.loc[Split:, Target].to_numpy(), exog = Exog.iloc[Split:].to_numpy(), refit = False)

y_pred = array(ARIMAXFuture.fittedvalues[-len(Test):], dtype = float)

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# Data augmentation
X_train, y_train = Augmentation(X_train, y_train, Copies = 5, noiseStd = 0.03)
print(f"\nShape of X-Train: {X_train.shape}\nShape of y-Train: {y_train.shape}\nShape of X-Test: {X_test.shape}\nShape of y-test: {y_test.shape}")

# SVR-based Regressor
Model, modelName = SVR(C = 1.0, epsilon = 0.1, kernel = "rbf",), "SVR"

History = Model.fit(X_train.reshape(len(X_train), -1), y_train)

y_pred = History.predict(X_test.reshape(len(X_test), -1))

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# KNN-based Regressor
Model, modelName = KNeighborsRegressor(metric = "minkowski", n_neighbors = 5, p = 2, weights = "distance"), "KNN"

History = Model.fit(X_train.reshape(len(X_train), -1), y_train)

y_pred = History.predict(X_test.reshape(len(X_test), -1))

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# Preparing targets for neural network regressors
y_train, y_validation, y_test = y_train.reshape(-1, 1), y_validation.reshape(-1, 1), y_test.reshape(-1, 1)

# Multi-Layer Perceptron-based Regressor
Inputs, modelName, TCB = Input(shape=(timeStep, X_train.shape[2])), "MLP", TestCallback()
Model = KerasModel(inputs = Inputs, outputs = Dense(1)(Dense(Units, activation = ReLU)(Flatten()(Inputs))))

Model.compile(loss = lossFunction, metrics = Metric, optimizer = Adam(learning_rate = learningRate))

History = Model.fit(X_train, y_train, batch_size = batchSize, callbacks = [TCB], epochs = Epochs, shuffle = False, validation_data = (X_validation, y_validation), verbose = OFF)

y_pred = Model.predict(X_test, verbose = OFF)#.flatten()

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# Convolutional Neural Network-based Regressor
Inputs, modelName, TCB = Input(shape = (timeStep, X_train.shape[2])), "CNN", TestCallback()

Model = KerasModel(inputs = Inputs, outputs = Dense(1)(Flatten()(Conv1D(activation = ReLU, filters = Units, kernel_size = 3, padding = "causal")(Inputs))))

Model.compile(loss = lossFunction, metrics = Metric, optimizer = Adam(learning_rate = learningRate))

History = Model.fit(X_train, y_train, batch_size = batchSize, callbacks = [TCB], epochs = Epochs, shuffle = False, validation_data = (X_validation, y_validation), verbose = OFF)

y_pred = Model.predict(X_test, verbose = OFF)#.flatten()

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# Temporal Convolutional Network-based Regressor
Inputs, modelName, TCB = Input(shape = (timeStep, X_train.shape[2])), "TCN", TestCallback()

Outputs = Inputs

for Dilation in [1, 2]:

    Residual = Outputs

    Outputs = Conv1D(filters = Units, kernel_size = 3, padding = "causal", dilation_rate = Dilation)(Conv1D(filters = Units, kernel_size = 3, padding = "causal", dilation_rate = Dilation, activation = ReLU)(Outputs))

    if Residual.shape[-1] != 32:
        Residual = Conv1D(filters=32, kernel_size=1, padding="same")(Residual)

    Outputs = Activation(ReLU)(Add()([Outputs, Residual]))

Model = KerasModel(inputs = Inputs, outputs = Dense(1)(Lambda(lambda Tensor: Tensor[:, -1, :])(Outputs)))

Model.compile(loss = lossFunction, metrics = Metric, optimizer = Adam(learning_rate = learningRate))

History = Model.fit(X_train, y_train, batch_size = batchSize, callbacks = [TCB], epochs = Epochs, shuffle = False, validation_data = (X_validation, y_validation), verbose=OFF)

y_pred = Model.predict(X_test, verbose = OFF)#.flatten()

EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
RMSEs[modelName] = sqrt(MSEs[modelName])

# Unidirectional Recurrent Neural Network-based Regressors
for model in Models:
    Model, modelName, TCB = Sequential([model(units = Units, activation = Tanh, input_shape = (timeStep, 3)), Dense(1, activation = Linear)]), Models[model], TestCallback()

    Title = f"{modelName}-based Regressor"
    
    Model.compile(loss = lossFunction, metrics = Metric, optimizer = Adam(learning_rate = learningRate))
    
    History = Model.fit(X_train, y_train, batch_size = batchSize, callbacks = [TCB], epochs = Epochs, shuffle = False, validation_data = (X_validation, y_validation), verbose = OFF)

    y_pred = Model.predict(X_test, verbose = OFF)#.flatten()

    EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
    RMSEs[modelName] = sqrt(MSEs[modelName])
    
    # Plotting the training history (losses)
    figure(figsize = figureSize)
    ion()
    plot(History.history[Loss], color = Blue)
    plot(History.history[validationLoss], color = Green)
    plot(range(len(TCB.loss)), TCB.loss, color = Red)
    title(Title)
    ylabel(YLabel)
    xlabel(XLabel)
    legend(Legends, loc = Location)
    savefig(Title, dpi = DPI)
    show()

    figure(figsize=figureSize)
    ion()
    plot(y_test.flatten() * Scaler.scale_[0] + Scaler.mean_[0], label="Actual")
    plot(y_pred.flatten() * Scaler.scale_[0] + Scaler.mean_[0], label="Predicted")
    title(f"{modelName}: Actual vs Predicted")
    xlabel("Test observations")
    ylabel("Mean temperature (°C)")
    legend()
    savefig(f"{modelName}_Predictions", dpi = DPI, bbox_inches = "tight")
    show()

# Bidirectional Recurrent Neural Network-based Regressors
for model in Models:
    Model, modelName, TCB = Sequential([Bidirectional(model(Units, activation = Tanh, input_shape = (timeStep, 3))), Dense(1, activation = Linear)]), f"Bi{Models[model]}", TestCallback()
    Title = f"{modelName}-based Regressor"
    Model.compile(loss = lossFunction, metrics = Metric, optimizer = Adam(learning_rate = learningRate))
    
    History = Model.fit(X_train, y_train, batch_size = batchSize, callbacks = [TCB], epochs = Epochs, shuffle = False, validation_data = (X_validation, y_validation), verbose = OFF)
    
    y_pred = Model.predict(X_test, verbose = OFF)#.flatten()

    EVSs[modelName], MaxAEs[modelName], MAEs[modelName], MSEs[modelName], MedAEs[modelName], R2Scores[modelName] = explained_variance_score(y_test, y_pred), abs(y_test - y_pred).max(), mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), median_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)
    RMSEs[modelName] = sqrt(MSEs[modelName])
    
    # Plotting the training history (losses)
    figure(figsize = figureSize)
    ion()
    plot(History.history[Loss], color = Blue)
    plot(History.history[validationLoss], color = Green)
    plot(range(len(TCB.loss)), TCB.loss, color = Red)
    title(Title)
    ylabel(YLabel)
    xlabel(XLabel)
    legend(Legends, loc = Location)
    savefig(Title, dpi = DPI)
    show()

    figure(figsize = figureSize)
    ion()
    plot(y_test.flatten() * Scaler.scale_[0] + Scaler.mean_[0], label="Actual")
    plot(y_pred.flatten() * Scaler.scale_[0] + Scaler.mean_[0], label="Predicted")
    title(f"{modelName}: Actual vs Predicted")
    xlabel("Test observations")
    ylabel("Mean temperature (°C)")
    legend()
    savefig(f"{modelName}_Predictions", dpi = DPI, bbox_inches = "tight")
    show()

print(f"Explained Variance Scores generated by all modelings: {EVSs}\n\nMaximum Absolute Errors generated by all modelings: {MaxAEs}\n\nMean Absolute Errors generated by all modelings: {MAEs}\n\nMean Squared Errors generated by all modelings: {MSEs}\n\nMedian Absolute Errors generated by all modelings: {MedAEs}\n\nR-Squared Scores generated by all modelings: {R2Scores}\n\nRoot Mean Squared Errors generated by all modelings: {RMSEs}\n\n\nSorted models considering corresponding generated Explained Variance Scores in descending order: {list(dict(sorted(EVSs.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated Maximum Errors in descending order: {list(dict(sorted(MaxAEs.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated Mean Absolute Errors in descending order: {list(dict(sorted(MAEs.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated Mean Squared Errors in descending order: {list(dict(sorted(MSEs.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated Median Absolute Errors in descending order: {list(dict(sorted(MedAEs.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated R2 scores in descending order: {list(dict(sorted(R2Scores.items(), key = lambda item: item[1])).keys())[::-1]}\n\nSorted models considering corresponding generated Root Mean Squared Errors in descending order: {list(dict(sorted(RMSEs.items(), key = lambda item: item[1])).keys())[::-1]}")
