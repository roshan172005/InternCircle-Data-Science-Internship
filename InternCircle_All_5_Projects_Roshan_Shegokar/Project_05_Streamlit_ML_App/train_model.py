import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

def train_and_save():
    df = sns.load_dataset('titanic').copy()
    features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']
    df = df[features + ['survived']].copy()
    df['age'] = df['age'].fillna(df.groupby(['pclass', 'sex'])['age'].transform('median'))
    df['fare'] = df['fare'].fillna(df['fare'].median())
    df['sex'] = df['sex'].map({'male': 0, 'female': 1})

    X = df[features]
    y = df['survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=4, min_samples_split=10, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, 'titanic_model.joblib')
    print(f"Saved titanic_model.joblib | Test Accuracy: {acc * 100:.2f}%")

if __name__ == '__main__':
    train_and_save()
