from sklearn.metrics import classification_report, confusion_matrix

from src.utils.logger import get_logger
logger = get_logger(__name__)
logger.info("Evaluation started")

def evalute_model(model, X_test, y_test):
    """
    Evaluates model on test data.

    Args:
        model: Trained model.
        X_test: Test features.
        y_test: Test labels.
    """
    preds = model.predict(X_test)
    logger.info("Classification Report:\n", classification_report(y_test, preds))
    logger.info("Confusion Matrix:\n", confusion_matrix(y_test, preds))