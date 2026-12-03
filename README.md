# Income Insight

Income Insight is a cloud based neural network application that predicts whether an individual's annual income is above or below $50K using the UCI Adult Income dataset. The application uses a PyTorch multilayer perceptron with a reproducible scikit learn preprocessing pipeline and is deployed across three cloud services. Streamlit provides the user interface, FastAPI hosts the machine learning model and prediction API, and Supabase stores the Adult Income data, model runs, artifacts, and prediction audit records. The application also provides model performance analysis, fairness auditing, batch prediction, and model documentation.

## Links
Youtube: https://youtu.be/1R-CymCtWNQ

Git repo: https://github.com/reecegerhart/CST435Topic2

## Live Deployment

| Tier | Platform                  | URL                                                       |
| ---- | ------------------------- | --------------------------------------------------------- |
| UI   | Streamlit Community Cloud | https://cst435topic2-azzzknyfkzokhdjk2b4fgy.streamlit.app/ |
| API  | Render                    | https://cst435topic2.onrender.com/healthz                         |
| Data | Supabase                  | https://cvjmrqlhdnjuxbkczwrn.supabase.co/rest/v1/                  |

The Supabase project reference is `cvjmrqlhdnjuxbkczwrn`.

## Product Purpose

Income Insight demonstrates how a neural network can be used to perform binary classification on real world tabular data. The model uses demographic, employment, education, and financial features from the UCI Adult Income dataset to estimate whether an individual earns more than $50K per year.

The project was designed as a complete cloud based machine learning product rather than only a model training exercise. Users can submit individual records or CSV files for prediction, examine model performance, compare trained configurations, review feature importance, and examine fairness metrics across protected groups.

Because income prediction can have important consequences for different groups, the application also provides information about model limitations and fairness. The system is intended primarily as an educational and analytical demonstration and should not be used as the sole basis for consequential decisions about individuals.

## Problem Statement

The goal of Income Insight is to develop a neural network capable of classifying whether an individual's annual income is at or below $50K or above $50K. The project uses the UCI Adult Income dataset, which contains demographic, educational, employment, and financial information.

This problem represents a binary classification task because every record belongs to one of two income classes. The challenge is that the input data contains both numerical and categorical features, missing values, and demographic characteristics that can reflect existing disparities within the underlying data.

The solution combines a scikit learn preprocessing pipeline with a PyTorch multilayer perceptron. The preprocessing pipeline converts the raw dataset into numerical features suitable for the neural network. The trained model then produces both an income classification and a probability for the predicted class.

## Dataset

The application uses the UCI Adult Income dataset rather than the synthetic dataset included in the original template. The dataset contains roughly 48,800 records and uses a binary income target consisting of `<=50K` and `>50K`.

The dataset was downloaded and loaded into the project's Supabase `adult_income` table. Each row represents one individual record used for model development and evaluation.

| Feature          | Type        | Description                           |
| ---------------- | ----------- | ------------------------------------- |
| `age`            | Numeric     | Age of the individual                 |
| `workclass`      | Categorical | Type of employment                    |
| `fnlwgt`         | Numeric     | Census sampling weight                |
| `education`      | Categorical | Highest education level               |
| `education_num`  | Numeric     | Numerical representation of education |
| `marital_status` | Categorical | Marital status                        |
| `occupation`     | Categorical | Occupation                            |
| `relationship`   | Categorical | Relationship status                   |
| `race`           | Categorical | Reported race                         |
| `sex`            | Categorical | Reported sex                          |
| `capital_gain`   | Numeric     | Capital gains                         |
| `capital_loss`   | Numeric     | Capital losses                        |
| `hours_per_week` | Numeric     | Hours worked per week                 |
| `native_country` | Categorical | Country of origin                     |
| `income`         | Target      | Income classification                 |

`fnlwgt` (a census sampling weight) and `education` (redundant with `education_num`) are dropped before the data is loaded, so they are not stored in `adult_income`. `sex` and `race` are stored for the bias audit but are **not** model inputs: the API rejects them with a 422 if a request includes them.

The dataset is divided into training, validation, and test sets. The training data is used to fit the preprocessing pipeline and neural network. The validation data is used to select the best model checkpoint and configuration. The test data remains held out until final evaluation.

## Algorithm of Solution

The solution uses a supervised neural network classification approach. Raw Adult Income records are first processed by a reproducible scikit learn pipeline. Numerical features are imputed and standardized, while categorical features are imputed and one hot encoded.

The transformed features are then passed to a PyTorch multilayer perceptron. The network contains multiple fully connected layers followed by nonlinear activation functions. The final layer produces a probability used to determine whether the predicted income class is `<=50K` or `>50K`.

The model is trained using the Adam optimizer and binary cross entropy loss. Multiple configurations are trained so that activation function, dropout, and network depth can be evaluated. Validation performance is used to select the best checkpoint, while the test data is reserved for final evaluation.

After training, the preprocessing pipeline and neural network are serialized together. The FastAPI service loads these artifacts and applies the same preprocessing operations whenever a new prediction is requested.

## Architecture

```text
                         HTTPS

                           │

                           ▼

┌──────────────────────┐        ┌──────────────────────────┐
│ Streamlit Cloud     │        │ FastAPI on Render       │
│                     │        │                         │
│ ui/app.py           │──────► │ Prediction API          │
│ Thin client         │◄────── │ PyTorch MLP             │
│ Score a Row         │        │ sklearn preprocessing   │
│ Score a CSV         │        │ Model artifacts         │
│ Performance         │        │ Fairness audit          │
│ Bias Audit          │        │                         │
│ Model Card          │        └────────────┬────────────┘
└──────────────────────┘                     │
                                             │ Service role
                                             ▼
                                  ┌────────────────────────┐
                                  │ Supabase               │
                                  │                        │
                                  │ adult_income           │
                                  │ runs                   │
                                  │ run_artifacts          │
                                  │ predictions            │
                                  └────────────────────────┘
```

Income Insight uses a three cloud architecture consisting of Streamlit Community Cloud, Render, and Supabase. Streamlit Community Cloud hosts the user interface and acts as a thin client. It sends prediction requests to the FastAPI service rather than containing the machine learning model itself.

Render hosts the FastAPI backend. FastAPI receives prediction requests, validates the input data, applies the serialized scikit learn preprocessing pipeline, and passes the processed data to the PyTorch multilayer perceptron. The API returns the predicted income class and probability to Streamlit. FastAPI also handles prediction logging and communicates with Supabase using service role credentials.

Supabase provides persistent storage for the Adult Income dataset, model runs, serialized model artifacts, and prediction audit records. This separation allows the user interface, machine learning service, and persistent data layer to operate independently while functioning together as one application.

## Neural Network

The original template used a single hidden layer, so the model was expanded into a multilayer perceptron for Income Insight. The selected baseline model contains two hidden layers with 128 and 64 neurons. ReLU activation is applied after each hidden layer, and dropout with a rate of 0.20 is used as a regularization technique.

```text
Input Features

      │
      ▼
Hidden Layer 1
128 neurons
      │
     ReLU
      │
   Dropout
      │
      ▼
Hidden Layer 2
64 neurons
      │
     ReLU
      │
      ▼
Output Layer
      │
      ▼
Income Prediction
```

The architecture is configurable through YAML files in `api/configs/`. The project supports ReLU, GELU, Tanh, and Leaky ReLU activation functions. It also supports different hidden layer configurations and dropout settings.

The deeper configuration uses four hidden layers with 256, 128, 64, and 32 neurons. These configurations allow the project to evaluate how network depth and regularization affect performance.

The model is implemented using PyTorch and trained with the Adam optimizer and binary cross entropy loss.

## MLP Training Process

The Income Insight multilayer perceptron is trained through repeated forward propagation and backpropagation across multiple epochs. During each training step, the preprocessed training data is passed through the network one batch at a time.

During forward propagation, the input matrix is multiplied by the weights of each layer and combined with the corresponding bias values. The resulting values are passed through the activation function before being provided to the next layer. For a hidden layer, the calculation can be represented as:

$$
Z^{(l)} = W^{(l)}A^{(l-1)} + b^{(l)}
$$

$$
A^{(l)} = ReLU(Z^{(l)})
$$

The final layer produces a probability representing the predicted likelihood that the individual's income is above $50K. Binary cross entropy is used as the cost function to measure the difference between the predicted probabilities and the actual income labels.

After calculating the cost, backpropagation calculates how much each model parameter contributed to the error. The derivatives of the cost with respect to the weights and biases are calculated using the chain rule. These gradients are then used by the Adam optimizer to update the model parameters.

$$
W^{(l)} = W^{(l)} - \eta \frac{\partial J}{\partial W^{(l)}}
$$

The training process repeats these forward propagation, cost calculation, backpropagation, and parameter update steps across multiple batches and epochs. The model therefore learns its weights gradually as it minimizes the training loss and improves its predictions.

After training, the network performs forward propagation on unseen test records to produce output probabilities. A threshold of 0.50 is applied to the probability to obtain the final predicted class. A probability below 0.50 is classified as `<=50K`, while a probability of 0.50 or greater is classified as `>50K`.

For the selected model, this process produced 85.8 percent test accuracy and a ROC AUC of 0.910. The results indicate that the trained MLP learned useful relationships between the input features and income classification, although the confusion matrix shows that the model has more difficulty correctly identifying the >50K class.


## Forward and Backward Propagation in Matrix Form

This section derives the computation that `api/training.py` performs, using column vectors (PyTorch stores the transpose, `x @ W.T`, but the algebra is the same). Let $n_0$ be the number of encoded input features after the scikit-learn pipeline (reported by `/schema`), let $n_\ell$ be the width of layer $\ell$, and let $n$ be the number of rows in a batch. The selected baseline has $L = 3$ weight layers with $n_1 = 128$, $n_2 = 64$, and $n_3 = 1$.

### Shapes

| Object | Shape | Baseline example |
| --- | --- | --- |
| Input batch $A^{(0)}$ | $n_0 \times n$ | $n_0 \times n$ |
| Weights $W^{(\ell)}$ and gradients $\partial\mathcal{L}/\partial W^{(\ell)}$ | $n_\ell \times n_{\ell-1}$ | $W^{(1)}$: $128 \times n_0$, $W^{(2)}$: $64 \times 128$, $W^{(3)}$: $1 \times 64$ |
| Biases $b^{(\ell)}$ and gradients $\partial\mathcal{L}/\partial b^{(\ell)}$ | $n_\ell \times 1$ | $b^{(1)}$: $128 \times 1$, $b^{(2)}$: $64 \times 1$, $b^{(3)}$: $1 \times 1$ |
| Pre-activations $Z^{(\ell)}$, activations $A^{(\ell)}$, errors $\delta^{(\ell)}$ | $n_\ell \times n$ | $128 \times n$, $64 \times n$, $1 \times n$ |

### Forward propagation

$$
Z^{(\ell)} = W^{(\ell)}A^{(\ell-1)} + b^{(\ell)}\mathbf{1}^{\top}, \qquad A^{(\ell)} = \phi\big(Z^{(\ell)}\big), \qquad \ell = 1, \dots, L-1
$$

$$
\hat{y} = \sigma\big(Z^{(L)}\big), \qquad \mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\Big]
$$

The shapes follow from the matrix product: $W^{(\ell)}A^{(\ell-1)}$ is $(n_\ell \times n_{\ell-1})(n_{\ell-1} \times n) = n_\ell \times n$, and the bias column $b^{(\ell)}\mathbf{1}^{\top}$ is broadcast across the $n$ columns. The inner dimensions must match at every step, which is why each layer's input width equals the previous layer's output width.

### Backward propagation (chain rule)

For a sigmoid output with binary cross-entropy, the chain rule collapses the output error to $\delta^{(L)} = \hat{y} - y$ (shape $1 \times n$). Each earlier error is the next error carried back through the transposed weights and multiplied elementwise by the activation derivative:

$$
\delta^{(\ell)} = \Big(W^{(\ell+1)\top}\delta^{(\ell+1)}\Big)\odot\phi'\big(Z^{(\ell)}\big)
$$

The shapes check: $W^{(\ell+1)\top}$ is $n_\ell \times n_{\ell+1}$ and $\delta^{(\ell+1)}$ is $n_{\ell+1} \times n$, so the product is $n_\ell \times n$, matching $Z^{(\ell)}$. The parameter gradients average over the batch:

$$
\frac{\partial\mathcal{L}}{\partial W^{(\ell)}} = \frac{1}{n}\,\delta^{(\ell)}A^{(\ell-1)\top}, \qquad \frac{\partial\mathcal{L}}{\partial b^{(\ell)}} = \frac{1}{n}\,\delta^{(\ell)}\mathbf{1}
$$

Here $(n_\ell \times n)(n \times n_{\ell-1}) = n_\ell \times n_{\ell-1}$, the same shape as $W^{(\ell)}$, and $(n_\ell \times n)(n \times 1) = n_\ell \times 1$, the same shape as $b^{(\ell)}$. Every gradient therefore has exactly the shape of the parameter it updates. The project uses Adam rather than plain gradient descent, but the gradients above are what Adam consumes.

### Worked XOR example

XOR cannot be solved by a single linear layer. Use two inputs, two ReLU hidden units, and one sigmoid output, so $W^{(1)}$ is $2 \times 2$, $b^{(1)}$ is $2 \times 1$, $W^{(2)}$ is $1 \times 2$, and $b^{(2)}$ is $1 \times 1$:

$$
W^{(1)} = \begin{bmatrix}1&1\\1&1\end{bmatrix},\; b^{(1)} = \begin{bmatrix}0\\-1\end{bmatrix},\; W^{(2)} = \begin{bmatrix}1&-2\end{bmatrix},\; b^{(2)} = -0.5
$$

| $x$ | $h = \mathrm{ReLU}(W^{(1)}x + b^{(1)})$ | $z = W^{(2)}h + b^{(2)}$ | $\hat{y} = \sigma(z)$ | class |
| --- | --- | --- | --- | --- |
| (0,0) | (0,0) | -0.5 | 0.378 | 0 |
| (0,1) | (1,0) | 0.5 | 0.622 | 1 |
| (1,0) | (1,0) | 0.5 | 0.622 | 1 |
| (1,1) | (2,1) | -0.5 | 0.378 | 0 |

Thresholding at 0.5 reproduces the XOR truth table. One backward pass and update on $x = (1,1)$, $y = 0$, with $\eta = 0.1$: the loss is $-\ln(1 - 0.3775) = 0.474$, and

$$
\delta^{(2)} = \hat{y} - y = 0.3775, \qquad \frac{\partial\mathcal{L}}{\partial W^{(2)}} = 0.3775\,[2,\;1] = [0.755,\;0.378]
$$

$$
\delta^{(1)} = \big(W^{(2)\top}\delta^{(2)}\big)\odot\mathrm{ReLU}'(z^{(1)}) = \begin{bmatrix}0.3775\\-0.755\end{bmatrix}, \qquad \frac{\partial\mathcal{L}}{\partial W^{(1)}} = \delta^{(1)}x^{\top} = \begin{bmatrix}0.378&0.378\\-0.755&-0.755\end{bmatrix}
$$

After the update, $W^{(1)} \approx \begin{bmatrix}0.962&0.962\\1.076&1.076\end{bmatrix}$, $b^{(1)} \approx \begin{bmatrix}-0.038\\-0.924\end{bmatrix}$, $W^{(2)} \approx \begin{bmatrix}0.924&-2.038\end{bmatrix}$, and $b^{(2)} \approx -0.538$. A second forward pass on $(1,1)$ gives a loss of about 0.243, down from 0.474, so a single step moves the network toward the correct answer. The same example is worked interactively in the Concepts tab of the Streamlit app.

### Why matrix multiplication gives expressive capacity

Without the nonlinearity $\phi$, stacking layers gains nothing: $W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = (W^{(2)}W^{(1)})x + \text{const}$ is still one linear map, so the network could only draw a single straight decision boundary and could never solve XOR. The nonlinearity breaks that collapse. In the XOR network the first matrix multiplication re-maps the plane into $h_1 = \mathrm{ReLU}(x_1 + x_2)$ and $h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$, a space where the two classes become linearly separable, and the second layer separates them with $h_1 - 2h_2$. Each row of a weight matrix is one learned feature direction, so a $128 \times n_0$ matrix builds 128 new features from combinations of the inputs, and the next layer builds features from those features. Width adds more directions per layer, and depth composes them, which is how the Income Insight MLP can represent interactions (for example between marital status, education, and capital gain) that a linear model on the same inputs cannot.

## Preprocessing

The preprocessing pipeline is implemented using scikit learn and is fitted using the training data only. This prevents information from the validation and test sets from influencing the preprocessing process and helps prevent data leakage.

Numeric features are processed by replacing missing values with the median value calculated from the training data. The numeric features are then standardized using `StandardScaler` so that features with different numerical ranges can be provided to the neural network on a more consistent scale.

Categorical features are processed by replacing missing values with `Unknown` and then converting categorical values into numerical representations using one hot encoding. This allows the neural network to process features such as work class, education, marital status, occupation, and native country.

The complete preprocessing pipeline is serialized together with the trained neural network. When a prediction is made, the same preprocessing steps used during training are applied to the new input data. Keeping the preprocessing pipeline with the model ensures that training and prediction use the same feature transformations.

## Training

Training is performed through the command line using `api/train.py` rather than through a long running HTTP request. This keeps model training separate from the deployed prediction service and allows different configurations to be trained and compared independently.

The baseline model can be trained with:

```bash
python -m api.train --config api/configs/default.yaml --activate
```

Additional configurations can be trained with:

```bash
python -m api.train --config api/configs/gelu.yaml
python -m api.train --config api/configs/no_dropout.yaml
python -m api.train --config api/configs/deep.yaml
```

The training process uses separate training, validation, and test data. The validation set is used to select the best model checkpoint, while the test set remains separate for final evaluation. Early stopping is used to stop training when validation performance stops improving.

Each completed training run stores its configuration and performance metrics in Supabase. The trained PyTorch model and preprocessing pipeline are serialized as model artifacts so the FastAPI service can load the selected model for prediction.

## Model Comparison

The project uses multiple configurations to perform a controlled comparison of neural network designs. The configurations vary activation function, dropout, and network depth while keeping the dataset and evaluation process consistent.

The baseline ReLU model uses two hidden layers with 128 and 64 neurons and a dropout rate of 0.20. The GELU configuration uses the same architecture while changing the activation function to GELU. The no dropout configuration removes dropout from the baseline architecture. The deep configuration uses four hidden layers with 256, 128, 64, and 32 neurons.

### Experimental controls

The activation experiment compares **ReLU, GELU, and tanh** on one architecture. Every configuration shares the same architecture (128 and 64 hidden units), dropout (0.20), learning rate, weight decay, batch size, epoch budget (60 with early stopping at patience 8), random seed (42), and the same stratified train, validation, and test split. The activation is the only difference. The dropout and depth configurations each change exactly one other setting from the same baseline.

The comparison tables are **generated by SQL, not typed by hand**. `db/migrations/002_run_comparison.sql` defines the `activation_comparison` view, which selects only runs that match the baseline in everything except the activation, and the `run_comparison` view, which lists every run with its seed and epoch budget. `python -m db.comparison_table --write` queries both views and rewrites the tables below. The Model Performance tab shows the same data from the `runs` table.

**Activation comparison (matched seed and budget):**

<!-- ACTIVATION_COMPARISON_START -->
| Run | Activation | Hidden sizes | Dropout | Epochs | Seed | Best epoch | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | gelu | 128/64 | 0.200 | 60 | 42 | 19 | 0.858 | 0.757 | 0.600 | 0.669 | 0.910 | 0.009 |
| 11 | relu | 128/64 | 0.200 | 60 | 42 | 23 | 0.858 | 0.755 | 0.600 | 0.669 | 0.911 | 0.009 |
| 13 | tanh | 128/64 | 0.200 | 60 | 42 | 52 | 0.857 | 0.736 | 0.624 | 0.676 | 0.909 | 0.010 |
<!-- ACTIVATION_COMPARISON_END -->

**All runs:**

The completed model runs produced the following results:

<!-- RUN_COMPARISON_START -->
| Run | Config | Hidden sizes | Activation | Dropout | Epochs | Seed | Best epoch | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline-relu | 128/64 | relu | 0.200 | 10 | 42 | 10 | 0.858 | 0.749 | 0.612 | 0.673 | 0.910 | 0.007 |
| 2 | baseline-relu | 128/64 | relu | 0.200 | 60 | 42 | 23 | 0.858 | 0.755 | 0.600 | 0.669 | 0.911 | 0.009 |
| 3 | deep-relu | 256/128/64/32 | relu | 0.200 | 60 | 42 | 10 | 0.858 | 0.747 | 0.614 | 0.674 | 0.910 | 0.011 |
| 4 | no-dropout | 128/64 | relu | 0 | 60 | 42 | 8 | 0.857 | 0.725 | 0.646 | 0.683 | 0.911 | 0.013 |
| 5 | baseline-relu | 128/64 | relu | 0.200 | 10 | 42 | 10 | 0.858 | 0.749 | 0.612 | 0.673 | 0.910 | 0.007 |
| 6 | baseline-relu | 128/64 | relu | 0.200 | 60 | 42 | 23 | 0.858 | 0.755 | 0.600 | 0.669 | 0.911 | 0.009 |
| 7 | no-dropout | 128/64 | relu | 0 | 60 | 42 | 8 | 0.857 | 0.725 | 0.646 | 0.683 | 0.911 | 0.013 |
| 8 | deep-relu | 256/128/64/32 | relu | 0.200 | 60 | 42 | 10 | 0.858 | 0.747 | 0.614 | 0.674 | 0.910 | 0.011 |
| 9 | baseline-relu | 128/64 | relu | 0.200 | 60 | 42 | 23 | 0.858 | 0.755 | 0.600 | 0.669 | 0.911 | 0.009 |
| 10 | baseline-gelu | 128/64 | gelu | 0.200 | 60 | 42 | 19 | 0.858 | 0.757 | 0.600 | 0.669 | 0.910 | 0.009 |
| 11 | baseline-relu | 128/64 | relu | 0.200 | 60 | 42 | 23 | 0.858 | 0.755 | 0.600 | 0.669 | 0.911 | 0.009 |
| 12 | baseline-gelu | 128/64 | gelu | 0.200 | 60 | 42 | 19 | 0.858 | 0.757 | 0.600 | 0.669 | 0.910 | 0.009 |
| 13 | baseline-tanh | 128/64 | tanh | 0.200 | 60 | 42 | 52 | 0.857 | 0.736 | 0.624 | 0.676 | 0.909 | 0.010 |
<!-- RUN_COMPARISON_END -->

The results show that GELU did not meaningfully outperform ReLU. GELU produced slightly higher precision, but recall and F1 were lower. The no dropout configuration produced the highest F1 score and recall, but its calibration was worse than the selected baseline. The deeper model produced only a small F1 improvement without improving accuracy.

The baseline ReLU configuration was selected because it provided a strong overall balance between classification performance and probability calibration. Its expected calibration error was 0.007, compared with 0.009 for GELU, 0.013 for no dropout, and 0.011 for the deeper configuration.

Each completed configuration is stored as a separate run in Supabase. Model selection was based on held out performance rather than simply choosing the configuration with the highest training accuracy.

## API Endpoints

| Method | Endpoint         | Purpose                                              |
| ------ | ---------------- | ---------------------------------------------------- |
| `POST` | `/predict`       | Predict income for one record                        |
| `POST` | `/predict_batch` | Predict income for a CSV upload                      |
| `GET`  | `/schema`        | Return the model feature contract                    |
| `GET`  | `/runs`          | List completed model runs                            |
| `GET`  | `/runs/{run_id}` | Retrieve a specific model run                        |
| `GET`  | `/audit`         | Return fairness metrics by protected attribute       |
| `GET`  | `/healthz`       | Check API and database health                        |
| `GET`  | `/version`       | Return application and framework version information |

The `/predict` endpoint validates the supplied feature schema before making a prediction. Predictions return both the predicted class and probability.

Each prediction is recorded in Supabase with a hash of the input features, predicted label, predicted probability, model run, and timestamp. This provides an audit trail of prediction activity without storing the complete input record in the prediction table.

The `/predict_batch` endpoint accepts CSV files and returns a prediction for each input row. The application validates the required columns before processing the file.

## Streamlit Application

The Streamlit application provides the user interface for the deployed product. It acts as a thin client and sends prediction requests to the FastAPI service rather than loading the machine learning model directly.

### Concepts

The Concepts tab explains the mathematics behind neural networks using matrix notation. It includes forward propagation, backpropagation, the cost function, weight updates, and a worked XOR example.

### Score a Row

The Score a Row tab creates the input form from the feature schema returned by the FastAPI `/schema` endpoint. A user can enter one individual's information and receive an income classification and probability.

### Score a CSV

The Score a CSV tab allows users to upload a CSV containing multiple records. The records are sent to `/predict_batch`, and the resulting predictions can be downloaded as a CSV file.

### Model Performance

The Model Performance tab displays the selected model's training and validation curves, confusion matrix, per class precision, recall, and F1 scores, calibration information, permutation importance, and completed model comparisons.

### Bias Audit

The Bias Audit tab displays false positive and false negative rates by protected attributes such as sex and race. These results allow model performance to be examined across different groups.

### Model Card

The Model Card documents the intended purpose of the model, dataset, architecture, performance, limitations, fairness concerns, and responsible use considerations.

## Model Evaluation

The active baseline ReLU model achieved 85.8 percent accuracy, 74.9 percent precision, 61.2 percent recall, an F1 score of 67.3 percent, and a ROC AUC of 0.910.

The confusion matrix provides additional information about the errors made by the model.

|              | Predicted <=50K | Predicted >50K |
| ------------ | --------------: | -------------: |
| Actual <=50K |            5215 |            359 |
| Actual >50K  |             681 |           1072 |

The model correctly classified 5,215 individuals in the <=50K class and 1,072 individuals in the >50K class. It produced 359 false positives and 681 false negatives.

The larger number of false negatives shows that the >50K class is more difficult for the model to identify. Its recall for the >50K class is approximately 61.2 percent, meaning that the model incorrectly classifies a substantial portion of people who actually belong to that class. This demonstrates why overall accuracy alone is not sufficient for evaluating the model.

Calibration is evaluated separately so that predicted probabilities can be compared with observed outcomes. The selected model has an expected calibration error of 0.007, indicating relatively good probability calibration.

Permutation importance was used to examine which features the model relies on most heavily. Marital status had the highest importance at approximately 0.0671, followed by capital gain at 0.0398, education number at 0.0375, and age at 0.0258.

Occupation had an importance of approximately 0.0168, while hours per week had an importance of approximately 0.0149. Relationship, capital loss, work class, and native country had lower importance values.

Permutation importance indicates which features the model relies on when making predictions. It does not prove that a feature directly causes differences in income.

## Fairness and Bias

Income prediction involves features that can reflect demographic and social differences in the underlying dataset. The application therefore includes a bias audit that calculates false positive and false negative rates for protected groups.

A false positive occurs when the model predicts an income above $50K when the actual income is at or below $50K. A false negative occurs when the model predicts an income at or below $50K when the actual income is above $50K.

For the active baseline model, the audit by sex produced a false positive rate of approximately 2.4 percent for females and 8.8 percent for males. The false negative rate was approximately 42.9 percent for females and 38.0 percent for males.

This corresponds to a false positive rate gap of approximately 6.4 percentage points and a false negative rate gap of approximately 4.9 percentage points.

These results show that the model does not make the same types of errors at the same rates across the groups. Males experience the higher false positive rate, while females experience the higher false negative rate.

The higher female false negative rate is particularly important because it means the model is more likely to incorrectly classify a woman whose actual income is above $50K as being at or below $50K.

A difference in performance between groups does not automatically prove intentional discrimination, but it provides evidence that should be investigated before using the model in a high impact setting. Because income classification can affect consequential decisions, the model should not be treated as an authoritative measure of an individual's economic potential.

### Audit scope

The audit is computed in SQL. The `audit_rates` view joins the logged test-split predictions to the `adult_income` table and reports false positive rate (FP / actual `<=50K`) and false negative rate (FN / actual `>50K`) for every group of each protected attribute, `sex` and `race`, per run. The Bias Audit tab of the Streamlit app reads that view and the API's `/audit` endpoint. The headline numbers above use `sex`, the attribute with the clearest two-group comparison; `race` is available in the same tab and view for a broader check, and small groups should be read with their sample sizes in mind. Because `sex` and `race` are not model inputs, the gap is not caused by the model reading those columns directly. Proxies are a plausible source: marital status has the highest permutation importance (about 0.067), and marital status and relationship can act as proxies for sex, as noted in `shared/data.py`. This audit shows that the gap exists; it does not by itself prove which feature causes it.

### Deployment context

Consider the most plausible misuse of an income classifier: an automated pre-screen for a loan, rental, or hiring workflow that routes applicants predicted `<=50K` to a rejection or a lower tier. In that setting a false negative is the costly error, because a qualified person is screened out. The audit shows the model makes that error for 42.9 percent of women who actually earn above $50K, compared with 38.0 percent of men, so qualified women would be screened out more often than qualified men. Men would be over-approved more often, with a false positive rate of 8.8 percent compared with 2.4 percent for women, which matters if approval carries financial risk. Income is also a poor stand-in for creditworthiness or job performance. For these reasons the model is not approved for any decision workflow and is published as a demonstration only.

### Mitigation options

Two mitigations are proposed for any future deployment, and both can be evaluated with the existing audit view.

1. **Post-processing with group-aware decision thresholds.** Choose the classification threshold per group on the validation split so false negative rates are closer to equal (an equalized-odds style adjustment), then re-run the audit on the test split. The trade-off is a small loss in overall accuracy and a policy question about using group membership at decision time, which may be restricted by law in some settings.
2. **Pre-processing with reweighing and proxy ablation.** Weight training rows so each combination of sex and income class has equal influence, and train variants that drop or coarsen the strongest proxies (`marital_status`, `relationship`). The trade-off is a possible drop in accuracy and the fact that other features can still carry the same signal, so the audit must be repeated after retraining.

Human review of predictions near the threshold, monitoring of group-level error rates after release, and a documented fairness review before any real use apply to both options.

## Database

Supabase provides persistent storage for the application.

The primary tables are:

```text
adult_income
runs
run_artifacts
predictions
```

The `adult_income` table stores the Adult Income dataset.

The `runs` table stores model architecture, hyperparameters, training information, and evaluation metrics.

The `run_artifacts` table stores serialized model and preprocessing artifacts.

The `predictions` table stores prediction audit information including the request hash, predicted label, predicted probability, model run, and timestamp.

Row level security is enabled on the database tables. The FastAPI service uses the Supabase service role for operations requiring write access, while the Streamlit application uses the Supabase anonymous key only for permitted read operations.

## Data Persisted / Not Persisted

**Persisted in Supabase**

| Table | What is stored |
| --- | --- |
| `adult_income` | The public UCI Adult Income rows, including `sex` and `race` (kept only for the bias audit), and each row's train, validation, or test split |
| `runs` | Hyperparameters, headline metrics, confusion matrix, per-class metrics, calibration bins, permutation importance, and the full training config |
| `run_artifacts` | The serialized scikit-learn pipeline and PyTorch model for each run (service role only) |
| `predictions` | One row per scored record: a SHA-256 hash of the model features, predicted label, predicted probability, the run that served it, a timestamp, and (for audit rows only) the `adult_income` row it came from |

**Not persisted**

- The raw feature values a user types into Score a Row or uploads in Score a CSV. Only a one-way hash of the ten model features is logged, so a stored prediction cannot be turned back into the person's inputs.
- Uploaded CSV files. The API scores them in memory and discards them.
- Names, contact details, or any identifier. The form and CSV schema have no such fields.
- Protected attributes from users. The API rejects `sex` and `race` in a request, so they exist only for the public dataset rows used in the audit.
- Anything written by the Streamlit tier. It makes read-only queries with the anon key and has no write access.

Row level security keeps `run_artifacts` and `predictions` unreadable by the anon key. Only `runs` and the aggregate `audit_rates`, `run_comparison`, and `activation_comparison` views are public.

## Testing and Reliability

The Pytest suite runs automatically on every push and pull request through GitHub Actions (`.github/workflows/ci.yml`, status badge at the top of this README). Locally, run `python -m pytest -v` from the repository root.

| File | What it covers |
| --- | --- |
| `tests/test_api.py` | Health and version endpoints, `/schema`, rejection of missing, mistyped, unknown, and protected fields (422), a valid prediction being scored and logged with a hashed request, batch row counts, a CSV missing a column, and audit attribute validation |
| `tests/test_regression.py` | A frozen reference row must keep scoring the same probability (tolerance 0.001) through both the prediction function and the API |
| `tests/test_training.py` | The MLP learns signal, reports every required metric and diagnostic, every activation trains, the same seed reproduces the same metrics, and the serialized scikit-learn and PyTorch artifact reloads to the same predictions |
| `tests/test_supabase_failure.py` | **Failure path.** With Supabase simulated as down, endpoints that need it return 503 with a readable message, bad input is still a 422, `/healthz` reports `degraded`, and the service still starts |
| `tests/test_supabase_roundtrip.py` | Live test that a successful `/predict` writes a row to the `predictions` table (skipped when no Supabase credentials are present, so CI skips it) |

The fitted scikit-learn preprocessing pipeline and the PyTorch network are serialized together and stored in `run_artifacts`. The API loads the active run's artifact when it starts, so the first request does not pay the loading cost, and falls back to loading on demand if the warm-up cannot reach Supabase.

## Model Strengths and Weaknesses

The primary strength of the Income Insight model is its overall predictive performance. The model achieved 85.8 percent accuracy and a 0.910 ROC AUC while using a reproducible preprocessing pipeline and a multilayer perceptron. The project also evaluates multiple model configurations instead of relying on a single architecture, and automated testing helps ensure that application changes do not unexpectedly affect predictions. The cloud architecture further demonstrates how the model, API, database, and user interface can operate together as a complete application.

The primary weakness is that performance is not equal across the two income classes. The model achieved 61.2 percent recall for the >$50K class and produced 681 false negatives compared with 359 false positives. The fairness audit also identified differences between males and females. Females had a higher false negative rate of 42.9 percent, while males had a higher false positive rate of 8.8 percent.

These results show that overall accuracy does not fully represent the model's limitations. The model should therefore be treated as an analytical demonstration rather than an authoritative system for making consequential decisions about individuals.

## Individual Contributions

This project was completed independently, so all project responsibilities were performed by me.

* Selected and prepared the UCI Adult Income dataset and configured the training data in Supabase.

* Developed the Supabase database structure, SQL migrations, and tables for adult income data, predictions, and training runs.

* Implemented the scikit learn preprocessing pipeline for missing value imputation, categorical encoding, and numerical scaling.

* Developed and trained the PyTorch multilayer perceptron with configurable hidden layers, activation functions, dropout, learning rate, weight decay, batch size, and epochs.

* Created controlled model experiments comparing ReLU, GELU, dropout, and network depth.

* Evaluated model performance using accuracy, precision, recall, F1 score, ROC AUC, expected calibration error, confusion matrix, calibration plots, and permutation importance.

* Developed the FastAPI backend and implemented the `/predict`, `/predict_batch`, `/schema`, `/audit`, `/healthz`, and `/version` endpoints.

* Implemented prediction logging, request hashing, model run tracking, and Supabase database integration.

* Implemented the fairness audit and analyzed false positive and false negative rates across sex groups.

* Developed the Streamlit user interface, including the Concepts, Score a Row, Score a CSV, Model Performance, Bias Audit, and Model Card tabs.

* Created the automated Pytest suite covering schema validation, batch prediction, frozen model regression behavior, training, API behavior, a Supabase-failure path, and Supabase prediction logging, and set up GitHub Actions CI to run it on every push.

* Wrote the SQL views that generate the model-comparison tables and the matrix-form derivation with the XOR worked example.

* Deployed the application using Streamlit Community Cloud, Render, and Supabase.

* Completed the Model Card, README documentation, engineering report, model comparison, fairness analysis, testing documentation, and presentation materials.

All code, testing, deployment, documentation, analysis, and presentation work in this repository represent my individual contributions to the project.


## Project Structure

```text
CST435Topic2/

│
├── README.md
├── MODEL_CARD.md
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── shared/
│   ├── data.py
│   └── schemas.py
│
├── api/
│   ├── main.py
│   ├── training.py
│   ├── train.py
│   ├── db.py
│   ├── configs/
│   │   ├── default.yaml
│   │   ├── gelu.yaml
│   │   ├── tanh.yaml
│   │   ├── noDropout.yaml
│   │   └── deep.yaml
│   └── requirements.txt
│
├── ui/
│   ├── app.py
│   └── requirements.txt
│
├── db/
│   ├── migrations/
│   │   ├── 001_init.sql
│   │   └── 002_run_comparison.sql
│   ├── load.py
│   └── comparison_table.py
│
├── models/
│
├── tests/
│   ├── conftest.py
│   ├── make_fixture.py
│   ├── test_api.py
│   ├── test_regression.py
│   ├── test_training.py
│   ├── test_supabase_failure.py
│   └── test_supabase_roundtrip.py
│
├── render.yaml
├── requirements-dev.txt
└── .env.example
```

## Deployment

The application is deployed across three cloud services.

Streamlit Community Cloud hosts the user interface and provides the product's interactive frontend.

Render hosts the FastAPI backend, prediction endpoints, preprocessing pipeline, and PyTorch model.

Supabase hosts the Adult Income dataset, model runs, model artifacts, prediction records, and fairness audit information.

The deployed Streamlit application is available at:

https://cst435topic2-azzzknyfkzokhdjk2b4fgy.streamlit.app/

The deployed FastAPI service is available at:

https://cst435topic2.onrender.com

The FastAPI health endpoint is available at:

https://cst435topic2.onrender.com/healthz

The Supabase project reference is:

`cvjmrqlhdnjuxbkczwrn`

## Product Presentation

The final product presentation demonstrates the application from end to end. The presentation covers the Streamlit interface, individual prediction, CSV prediction, neural network concepts, model performance, fairness auditing, implementation architecture, and cloud deployment.

Walkthrough video (solo submission): https://youtu.be/1R-CymCtWNQ

## Project Status

Income Insight is substantially complete and deployed across Streamlit Community Cloud, Render, and Supabase. The project uses the real UCI Adult Income dataset and includes a PyTorch multilayer perceptron, configurable model architecture, scikit learn preprocessing, multiple training configurations, model comparison, FastAPI prediction endpoints, batch CSV prediction, prediction logging, fairness auditing, and Streamlit performance visualizations.

Automated testing runs in GitHub Actions on every push and covers API validation, batch prediction, regression, training, a Supabase-failure path, and Supabase logging.

Model evaluation and fairness analysis have been completed. The selected model achieves 85.8 percent accuracy, 74.9 percent precision, 61.2 percent recall, 67.3 percent F1, and a 0.910 ROC AUC. The fairness audit has also been completed, including false positive and false negative rates by sex.

The Model Card, README links, walkthrough video, bias audit, and fairness discussion are complete for submission.

## Engineering Report

### Problem Statement

Income Insight addresses the problem of classifying whether an individual earns more than $50K per year using demographic and employment information from the UCI Adult Income dataset. The project uses a PyTorch multilayer perceptron to learn patterns in the dataset and produce a binary income classification. The goal is to develop a reproducible machine learning system that can preprocess input data, train and evaluate a neural network, provide predictions through a web application, and document the model's performance and potential fairness concerns. The system is deployed using Streamlit Community Cloud, Render, and Supabase so that the user interface, machine learning API, and persistent data storage are separated into distinct components.

### Algorithm of the Solution

The solution begins by loading the UCI Adult Income dataset and separating the input features from the binary income target. The preprocessing pipeline handles missing values, encodes categorical variables, and scales numerical features so that the data can be provided consistently to the neural network. The dataset is divided into training, validation, and test data. The training data is used to learn model parameters, the validation data is used to select the best model checkpoint, and the test data remains unseen until final evaluation.

The processed training data is passed through a PyTorch multilayer perceptron containing two hidden layers with 128 and 64 neurons. During forward propagation, each layer calculates a weighted combination of its inputs and bias values. The result is passed through the activation function before being provided to the next layer. The final layer produces a probability representing the predicted likelihood that an individual earns more than $50K.

Binary cross entropy is used as the cost function to measure the difference between the predicted probabilities and the actual income classes. After the loss is calculated, backpropagation applies the chain rule to calculate the derivatives of the loss with respect to the model weights and biases. The Adam optimizer then uses these gradients to update the model parameters. This process is repeated across multiple batches and epochs, allowing the network to gradually learn weights that reduce the training loss.

The training process uses early stopping based on validation performance. The best validation checkpoint is saved and later evaluated using the unseen test data. During prediction, the model performs forward propagation to produce an output probability. A threshold of 0.50 is then applied to convert the probability into a predicted class. A probability below 0.50 is classified as <=50K, while a probability of 0.50 or greater is classified as >50K.

The final model is evaluated using accuracy, precision, recall, F1 score, ROC AUC, expected calibration error, and a confusion matrix. Additional analysis uses permutation importance to examine feature reliance and a bias audit to compare false positive and false negative rates across sex groups.

### Decision Justifications

The Income Insight project uses a PyTorch multilayer perceptron to classify whether an individual earns more than $50K per year using information from the UCI Adult Income dataset. The selected model uses two hidden layers with 128 and 64 neurons, ReLU activation, and a dropout rate of 0.20. On the held out test data, the model achieved 85.8 percent accuracy, 74.9 percent precision, 61.2 percent recall, 67.3 percent F1, and a 0.910 ROC AUC.

Several configurations were tested to compare activation functions, network depth, and dropout. The baseline ReLU configuration achieved an F1 score of 0.673. The deeper ReLU configuration achieved a slightly higher F1 score of 0.674, while GELU achieved an F1 score of 0.669. The no dropout configuration achieved the highest F1 score at 0.683 and the highest recall at 64.6 percent, but its expected calibration error was 0.013 compared with 0.007 for the selected baseline.

GELU therefore did not meaningfully outperform ReLU. Although GELU produced slightly higher precision, it produced lower recall and F1, while its calibration was also slightly worse. The deeper model provided only a very small improvement in F1 without improving accuracy. The no dropout model produced stronger recall and F1, but had worse calibration. The baseline ReLU model was therefore selected because it provided a strong overall balance between classification performance and probability calibration.

The confusion matrix provides a clearer view of where the model struggles. The model correctly classified 5,215 individuals in the <=50K class and 1,072 individuals in the >50K class. It produced 359 false positives and 681 false negatives. Because there were substantially more false negatives than false positives, the model has more difficulty identifying individuals who actually earn more than $50K. Its recall for the >50K class was approximately 61.2 percent. This means that a significant portion of individuals who actually belong to the higher income class were incorrectly classified as earning <=50K.

Permutation importance was used to determine which features the model relied on most when making predictions. Marital status had the highest importance at 0.06708, followed by capital gain at 0.03980, education number at 0.03752, and age at 0.02580. Occupation had an importance of 0.01677, while hours per week had an importance of 0.01485. These results provide evidence about which features are most important to the model's predictive behavior. They should not be interpreted as evidence that these features directly cause differences in income.

### Bias and Fairness Reflection

The bias audit evaluated false positive and false negative rates by sex. The model produced a false positive rate of 2.4 percent for females and 8.8 percent for males, resulting in a false positive rate gap of approximately 6.4 percentage points.

The false negative rate was 42.9 percent for females and 38.0 percent for males, resulting in a false negative rate gap of approximately 4.9 percentage points.

These results demonstrate that the model does not make errors equally across the two groups. Males experience more false positives, while females experience more false negatives. The higher female false negative rate means the model is more likely to classify a woman who actually earns above $50K as earning at or below $50K.

Because the Adult dataset contains demographic disparities, these differences should be investigated before using the model in a consequential setting. A difference in error rates does not by itself establish intentional discrimination, but it provides evidence that should not be ignored. The model should not be used as the sole basis for decisions involving employment, lending, compensation, or other situations where an incorrect prediction could significantly affect a person.

Additional validation, fairness analysis, monitoring, and human oversight would be necessary for any consequential use. The bias audit should be treated as evidence for further investigation rather than as proof that the model is intentionally discriminatory.

### Worldview Reflection

Christian ethics emphasizes impartial judgment as a responsibility rather than simply a preference. Deuteronomy 1:17 states, "You shall not be partial in judgment" (English Standard Version Bible, 2001).

The bias audit shows that women are treated worse with respect to false negatives because 42.9 percent of women who actually earn more than $50K were incorrectly classified, compared with 38.0 percent of men. At the same time, men experience the higher false positive rate. This demonstrates that fairness cannot be represented by a single overall metric because different groups can experience different types of errors.

Before deployment, the development team owes the group experiencing the greater disadvantage careful investigation and responsible action. This includes examining the source of the disparity, testing alternative preprocessing and modeling approaches, monitoring performance across groups, and determining whether the model is appropriate for its intended use.

Human oversight should remain part of any consequential decision, and model predictions should be treated as estimates rather than unquestionable judgments. Responsible development requires considering how model errors affect different people rather than focusing only on overall accuracy.

Deuteronomy 1:17 goes on to say that judges must "hear the small and the great alike" (English Standard Version Bible, 2001). A model that is quietly more wrong about one group than another fails that standard even when no one intended it, because the cost of its errors falls unevenly on people who never chose to be scored. Stewardship of disparate impact means treating the audit numbers as a duty rather than a footnote: once I know that women who earn above $50K are screened out about five percentage points more often, I am responsible for what happens next. In the pre-screening scenario above, that means not shipping the model as a gatekeeper, disclosing the false negative gap and the 42.9 percent figure to anyone who would rely on it, and committing to the two mitigations (group-aware thresholds, and reweighing with proxy ablation) with a repeat audit before any use. Responsible disclosure also means publishing the limits where users will see them, which is why the audit, the model card, and the Bias Audit tab are part of the product itself and not only part of this report. Being honest about a model's disparate impact, and acting on it, is a way of being faithful with something entrusted to me and of treating the people affected as persons owed equal weight.

### Testing and Validation

The project includes automated Pytest tests covering the required API behavior and model regression behavior. The tests validate the schema used by `/predict`, verify that invalid and missing fields are rejected, and confirm that `/predict_batch` returns the same number of predictions as the input rows.

A frozen reference row is used as a regression test to verify that the model probability remains stable within the required tolerance of ±0.001. This protects against unintended changes to the model or preprocessing pipeline.

A Supabase integration test confirms that a successful `/predict` request creates a corresponding row in the `predictions` table. This verifies that prediction logging works as required and that the API communicates correctly with the database.

A failure-path test suite simulates a Supabase outage and confirms the API answers 503 with a clear message, still rejects bad input with 422, reports `degraded` on `/healthz`, and still starts. The suite runs in GitHub Actions on every push, giving automated evidence that prediction, validation, batch processing, regression, training, and database-failure behaviors work as intended.

### Deployment

Income Insight uses a three cloud architecture. Streamlit Community Cloud provides the user interface, Render hosts the FastAPI backend and machine learning model, and Supabase provides persistent database storage.

Streamlit communicates with FastAPI for prediction requests. FastAPI handles model inference, input validation, prediction logging, and communication with Supabase. Supabase stores the Adult Income data, training runs, model artifacts, prediction records, and audit information.

The deployed application is available through Streamlit Community Cloud, while the API is available through Render. The Supabase project stores the persistent information required by the application. This separation allows the user interface to remain a thin client while the trained model and prediction logic remain behind the API.

### Conclusion

Overall, Income Insight demonstrates a complete machine learning application that connects data preparation, neural network training, model evaluation, automated testing, cloud deployment, and fairness analysis.

The selected model achieved strong overall classification performance with 85.8 percent accuracy and a 0.910 ROC AUC. However, the confusion matrix shows that the model has greater difficulty identifying the >$50K class. The model also does not produce equal error rates across the evaluated sex groups, with women experiencing a higher false negative rate and men experiencing a higher false positive rate.

The controlled comparison shows that different architecture and regularization choices produce different tradeoffs between classification performance and calibration. The selected ReLU model was chosen because it provided a strong balance rather than simply maximizing one metric.

These findings demonstrate why responsible machine learning requires more than maximizing accuracy. Before the model could be used for consequential real world decisions, its group level performance should continue to be evaluated, disparities should be investigated, and appropriate human oversight should be maintained. The model should be treated as a predictive tool rather than an unquestionable decision maker.

## References

Dua, D., & Graff, C. (2019). *UCI machine learning repository*. University of California, Irvine, School of Information and Computer Sciences.

English Standard Version Bible. (2001). *Holy Bible, English Standard Version*. Crossway.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An imperative style, high performance deep learning library. *Advances in Neural Information Processing Systems, 32*.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, O., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825 to 2830.
