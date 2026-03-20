from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate(model, X_test, y_test):

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print("Accuracy:", acc)

    print("Confusion Matrix:")

    print(confusion_matrix(y_test, pred))