import pandas as pd
import os


from src.utils.logger import get_logger
logger = get_logger(__name__)
logger.info("Data ingestion started")

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads CSV data into a pandas DataFrame
    
    Args:
        file_path (str): Path of the CSV file.
        
    Returns:
        DataFrame -> Loaded Dataset.
    """

    logger.info(f"Loading data from: {file_path}")

    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info(f"File found. Reading CSV....")

    df = pd.read_csv(file_path)

    logger.info(f"Successfully loaded dataset with shape: {df.shape}")

    return df