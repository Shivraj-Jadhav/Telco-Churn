import great_expectations as ge
import pandas as pd


def validate_telco_data(df: pd.DataFrame) -> tuple[bool, list[dict]]:
    """Validate raw Telco Customer Churn DataFrame using Great Expectations 1.x."""
    required_columns = [
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
    ]

    context = ge.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas(name="telco_pandas")
    data_asset = data_source.add_dataframe_asset(name="telco_df")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("telco_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    expectations = [ge.expectations.ExpectColumnToExist(column=col) for col in required_columns]
    expectations.extend([
        ge.expectations.ExpectColumnValuesToNotBeNull(column="customerID"),
        ge.expectations.ExpectColumnValuesToBeUnique(column="customerID"),
        ge.expectations.ExpectColumnValuesToBeInSet(column="gender", value_set=["Male", "Female"]),
        ge.expectations.ExpectColumnValuesToBeInSet(column="Churn", value_set=["Yes", "No"]),
        ge.expectations.ExpectColumnValuesToBeBetween(column="tenure", min_value=0),
        ge.expectations.ExpectColumnValuesToBeBetween(column="MonthlyCharges", min_value=0),
        ge.expectations.ExpectTableRowCountToBeBetween(min_value=100),
    ])

    failed = []
    for exp in expectations:
        res = batch.validate(exp)
        if not res.success:
            failed.append(res.to_json_dict())

    return len(failed) == 0, failed
