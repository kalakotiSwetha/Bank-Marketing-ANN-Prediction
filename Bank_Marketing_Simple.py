import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# same random numbers each time
tf.keras.utils.set_random_seed(42)


# ## 2. Load the data

# In[ ]:


train_df = pd.read_csv("train.csv", sep=";")
test_df = pd.read_csv("test.csv", sep=";")

print(train_df.shape)
print(test_df.shape)


# In[ ]:


train_df.head()


# In[ ]:


train_df.tail()


# In[ ]:


print(train_df.columns)
train_df.info()


# In[ ]:


train_df.describe()


# ## 3. EDA

# In[ ]:


print(train_df.isnull().sum())
print("Duplicates:", train_df.duplicated().sum())


# In[ ]:


print(train_df["y"].value_counts())

sns.countplot(x="y", data=train_df)
plt.title("Subscribed or not")
plt.show()


# Observation: (write what you see)

# ### Numerical columns

# In[ ]:


sns.histplot(train_df["age"], bins=30)
plt.title("age distribution")
plt.show()

sns.boxplot(x=train_df["age"])
plt.title("age outliers")
plt.show()


# Observation: 

# In[ ]:


sns.histplot(train_df["balance"], bins=30)
plt.title("balance distribution")
plt.show()

sns.boxplot(x=train_df["balance"])
plt.title("balance outliers")
plt.show()


# Observation: 

# In[ ]:


sns.histplot(train_df["duration"], bins=30)
plt.title("duration distribution")
plt.show()

sns.boxplot(x=train_df["duration"])
plt.title("duration outliers")
plt.show()


# Observation: 

# In[ ]:


sns.histplot(train_df["campaign"], bins=30)
plt.title("campaign distribution")
plt.show()

sns.boxplot(x=train_df["campaign"])
plt.title("campaign outliers")
plt.show()


# Observation: 

# In[ ]:


train_df[["day", "pdays", "previous"]].hist(figsize=(10, 6))
plt.show()


# Observation: 

# ### Categorical columns

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="job", hue="y", data=train_df)
plt.title("job and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="marital", hue="y", data=train_df)
plt.title("marital and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="education", hue="y", data=train_df)
plt.title("education and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="default", hue="y", data=train_df)
plt.title("default and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="housing", hue="y", data=train_df)
plt.title("housing and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="loan", hue="y", data=train_df)
plt.title("loan and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="contact", hue="y", data=train_df)
plt.title("contact and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="month", hue="y", data=train_df)
plt.title("month and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# In[ ]:


plt.figure(figsize=(10, 4))
sns.countplot(x="poutcome", hue="y", data=train_df)
plt.title("poutcome and subscription")
plt.xticks(rotation=45)
plt.show()


# Observation: 

# ## 4. Preprocessing
# All test rows are also present in the training file. We remove them so the test is fair.
# 
# Joining both tables and dropping every row that appears twice leaves only the rows that are not in test.

# In[ ]:


train_df = pd.concat([train_df, test_df]).drop_duplicates(keep=False)
print(train_df.shape)


# `duration` is known only after the call, so we remove it. Then we change yes/no to 1/0.

# In[ ]:


X = train_df.drop(["y", "duration"], axis=1)
y = train_df["y"].map({"no": 0, "yes": 1})

X_test = test_df.drop(["y", "duration"], axis=1)
y_test = test_df["y"].map({"no": 0, "yes": 1})


# One-hot encoding: each category becomes its own 0/1 column.

# In[ ]:


X = pd.get_dummies(X, dtype=float)
X_test = pd.get_dummies(X_test, dtype=float)

# test must have the same columns in the same order
X_test = X_test.reindex(columns=X.columns, fill_value=0)
print(X.shape)
print(X_test.shape)


# In[ ]:


X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(X_train.shape)
print(X_val.shape)


# Scaling: fit only on training data.

# In[ ]:


number_columns = ["age", "balance", "day", "campaign", "pdays", "previous"]
X_train = X_train.astype(float)
X_val = X_val.astype(float)
X_test = X_test.astype(float)

scaler = StandardScaler()
X_train[number_columns] = scaler.fit_transform(X_train[number_columns])
X_val[number_columns] = scaler.transform(X_val[number_columns])
X_test[number_columns] = scaler.transform(X_test[number_columns])


# ## 5. ANN models
# There are very few `yes` customers, so a mistake on a `yes` counts 7 times more.

# In[ ]:


class_weight = {0: 1, 1: 7}
n = X_train.shape[1]


# ### Model 1: Baseline

# In[ ]:


model1 = Sequential()
model1.add(Input(shape=(n,)))
model1.add(Dense(32, activation="relu"))
model1.add(Dropout(0.2))
model1.add(Dense(16, activation="relu"))
model1.add(Dropout(0.2))
model1.add(Dense(1, activation="sigmoid"))

model1.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history1 = model1.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred1 = (model1.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred1))
print("Precision:", precision_score(y_val, pred1))
print("F1:", f1_score(y_val, pred1))


# ### Model 2: tanh activation

# In[ ]:


model2 = Sequential()
model2.add(Input(shape=(n,)))
model2.add(Dense(32, activation="tanh"))
model2.add(Dropout(0.2))
model2.add(Dense(16, activation="tanh"))
model2.add(Dropout(0.2))
model2.add(Dense(1, activation="sigmoid"))

model2.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history2 = model2.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred2 = (model2.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred2))
print("Precision:", precision_score(y_val, pred2))
print("F1:", f1_score(y_val, pred2))


# ### Model 3: Three hidden layers

# In[ ]:


model3 = Sequential()
model3.add(Input(shape=(n,)))
model3.add(Dense(64, activation="relu"))
model3.add(Dropout(0.2))
model3.add(Dense(32, activation="relu"))
model3.add(Dropout(0.2))
model3.add(Dense(16, activation="relu"))
model3.add(Dropout(0.2))
model3.add(Dense(1, activation="sigmoid"))

model3.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history3 = model3.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred3 = (model3.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred3))
print("Precision:", precision_score(y_val, pred3))
print("F1:", f1_score(y_val, pred3))


# ### Model 4: More neurons

# In[ ]:


model4 = Sequential()
model4.add(Input(shape=(n,)))
model4.add(Dense(64, activation="relu"))
model4.add(Dropout(0.2))
model4.add(Dense(32, activation="relu"))
model4.add(Dropout(0.2))
model4.add(Dense(1, activation="sigmoid"))

model4.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history4 = model4.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred4 = (model4.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred4))
print("Precision:", precision_score(y_val, pred4))
print("F1:", f1_score(y_val, pred4))


# ### Model 5: Batch size 256

# In[ ]:


model5 = Sequential()
model5.add(Input(shape=(n,)))
model5.add(Dense(32, activation="relu"))
model5.add(Dropout(0.2))
model5.add(Dense(16, activation="relu"))
model5.add(Dropout(0.2))
model5.add(Dense(1, activation="sigmoid"))

model5.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history5 = model5.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=256,
    class_weight=class_weight)


# In[ ]:


pred5 = (model5.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred5))
print("Precision:", precision_score(y_val, pred5))
print("F1:", f1_score(y_val, pred5))


# ### Model 6: 10 epochs

# In[ ]:


model6 = Sequential()
model6.add(Input(shape=(n,)))
model6.add(Dense(32, activation="relu"))
model6.add(Dropout(0.2))
model6.add(Dense(16, activation="relu"))
model6.add(Dropout(0.2))
model6.add(Dense(1, activation="sigmoid"))

model6.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history6 = model6.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred6 = (model6.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred6))
print("Precision:", precision_score(y_val, pred6))
print("F1:", f1_score(y_val, pred6))


# ### Model 7: Dropout 0.4

# In[ ]:


model7 = Sequential()
model7.add(Input(shape=(n,)))
model7.add(Dense(32, activation="relu"))
model7.add(Dropout(0.4))
model7.add(Dense(16, activation="relu"))
model7.add(Dropout(0.4))
model7.add(Dense(1, activation="sigmoid"))

model7.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history7 = model7.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30, batch_size=64,
    class_weight=class_weight)


# In[ ]:


pred7 = (model7.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred7))
print("Precision:", precision_score(y_val, pred7))
print("F1:", f1_score(y_val, pred7))


# ### Model 8: Callbacks

# In[ ]:


model8 = Sequential()
model8.add(Input(shape=(n,)))
model8.add(Dense(32, activation="relu"))
model8.add(Dropout(0.2))
model8.add(Dense(16, activation="relu"))
model8.add(Dropout(0.2))
model8.add(Dense(1, activation="sigmoid"))

model8.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint("best_model.keras", monitor="val_loss", save_best_only=True)

history8 = model8.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50, batch_size=64,
    class_weight=class_weight,
    callbacks=[early_stop, checkpoint])


# In[ ]:


pred8 = (model8.predict(X_val) > 0.5).astype(int)
print("Recall:", recall_score(y_val, pred8))
print("Precision:", precision_score(y_val, pred8))
print("F1:", f1_score(y_val, pred8))


# ## 6. Compare the models

# In[ ]:


results = pd.DataFrame({
    "Model": ['Baseline', 'tanh', '3 layers', 'More neurons', 'Batch 256', '10 epochs', 'Dropout 0.4', 'Callbacks'],
    "F1": [
        f1_score(y_val, pred1),
        f1_score(y_val, pred2),
        f1_score(y_val, pred3),
        f1_score(y_val, pred4),
        f1_score(y_val, pred5),
        f1_score(y_val, pred6),
        f1_score(y_val, pred7),
        f1_score(y_val, pred8)
    ]
})

results.sort_values("F1", ascending=False)


# Pick the model with the highest F1 in your table and put its number in the next cell.

# In[ ]:


best_model = model5
best_history = history5


# In[ ]:


plt.plot(best_history.history["loss"], label="train")
plt.plot(best_history.history["val_loss"], label="validation")
plt.title("Loss")
plt.legend()
plt.show()

plt.plot(best_history.history["accuracy"], label="train")
plt.plot(best_history.history["val_accuracy"], label="validation")
plt.title("Accuracy")
plt.legend()
plt.show()


# ## 7. Test the best model

# In[ ]:


train_pred = (best_model.predict(X_train) > 0.5).astype(int)
test_pred = (best_model.predict(X_test) > 0.5).astype(int)

print("Train accuracy:", accuracy_score(y_train, train_pred))
print("Test accuracy:", accuracy_score(y_test, test_pred))
print(classification_report(y_test, test_pred))


# In[ ]:


cm = confusion_matrix(y_test, test_pred)
sns.heatmap(cm, annot=True, fmt="d")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# False positive: we call a customer who says no (wasted call).
# 
# False negative: we skip a customer who would say yes (lost sale).

# ## 8. Save files

# In[ ]:


best_model.save("ann_model.keras")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "columns.pkl")


# Write these version numbers in `requirements.txt`.

# In[ ]:


print("tensorflow==" + tf.__version__)
print("scikit-learn==" + sklearn.__version__)
print("pandas==" + pd.__version__)
print("numpy==" + np.__version__)
print("joblib==" + joblib.__version__)

