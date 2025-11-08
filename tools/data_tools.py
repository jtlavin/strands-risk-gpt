"""
Data access tools for credit scoring data
These functions will be used by LangChain agents as tools
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import config

# Global variable to cache data
_data_cache = None

def load_data() -> pd.DataFrame:
    """Load credit data from CSV (with caching)"""
    global _data_cache

    if _data_cache is None:
        try:
            _data_cache = pd.read_csv(config.SAMPLE_DATA_FILE)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Data file not found: {config.SAMPLE_DATA_FILE}\n"
                f"Please run 'python generate_sample_data.py' first."
            )

    return _data_cache

def get_customer_score(customer_id: str) -> Dict[str, Any]:
    """
    Get credit score and decision for a specific customer

    Args:
        customer_id: Customer ID (e.g., "CUST0001")

    Returns:
        Dictionary with customer details, score, and approval status
    """
    df = load_data()

    customer = df[df['customer_id'] == customer_id]

    if customer.empty:
        return {"error": f"Customer {customer_id} not found"}

    customer_dict = customer.iloc[0].to_dict()

    return {
        "customer_id": customer_dict["customer_id"],
        "customer_name": customer_dict["customer_name"],
        "credit_score": customer_dict["credit_score"],
        "approval_status": customer_dict["approval_status"],
        "loan_amount": customer_dict["loan_amount"],
    }

def get_customer_features(customer_id: str) -> Dict[str, Any]:
    """
    Get all features for a customer

    Args:
        customer_id: Customer ID

    Returns:
        Dictionary with all customer features
    """
    df = load_data()

    customer = df[df['customer_id'] == customer_id]

    if customer.empty:
        return {"error": f"Customer {customer_id} not found"}

    return customer.iloc[0].to_dict()

def get_rejection_reasons(customer_id: str) -> Dict[str, Any]:
    """
    Get detailed rejection reasons for a customer

    Args:
        customer_id: Customer ID

    Returns:
        Dictionary with rejection reasons and contributing factors
    """
    df = load_data()

    customer = df[df['customer_id'] == customer_id]

    if customer.empty:
        return {"error": f"Customer {customer_id} not found"}

    customer_dict = customer.iloc[0].to_dict()

    if customer_dict["approval_status"] == "APPROVED":
        return {
            "customer_id": customer_id,
            "approval_status": "APPROVED",
            "message": "This customer's loan was approved"
        }

    return {
        "customer_id": customer_id,
        "approval_status": "REJECTED",
        "credit_score": customer_dict["credit_score"],
        "rejection_reasons": customer_dict["rejection_reasons"],
        "top_contributing_factors": customer_dict["top_contributing_factors"],
    }

def explain_feature_impact(customer_id: str) -> Dict[str, Any]:
    """
    Explain how each feature impacted the customer's score

    Args:
        customer_id: Customer ID

    Returns:
        Dictionary with feature contributions and explanations
    """
    df = load_data()

    customer = df[df['customer_id'] == customer_id]

    if customer.empty:
        return {"error": f"Customer {customer_id} not found"}

    customer_dict = customer.iloc[0].to_dict()

    # Calculate contributions
    feature_names = list(config.MODEL_COEFFICIENTS["features"].keys())
    contributions = {}

    for feature in feature_names:
        coef = config.MODEL_COEFFICIENTS["features"][feature]
        value = customer_dict[feature]
        contribution = coef * value

        # Get explanation
        direction = "positive" if contribution > 0 else "negative"
        explanation = config.FEATURE_EXPLANATIONS[feature][direction]

        contributions[feature] = {
            "value": value,
            "coefficient": coef,
            "contribution": round(contribution, 4),
            "impact": direction,
            "explanation": explanation,
            "friendly_name": config.FEATURE_DESCRIPTIONS[feature]
        }

    # Sort by absolute contribution
    sorted_contributions = dict(
        sorted(contributions.items(), key=lambda x: abs(x[1]["contribution"]), reverse=True)
    )

    return {
        "customer_id": customer_id,
        "credit_score": customer_dict["credit_score"],
        "approval_status": customer_dict["approval_status"],
        "feature_impacts": sorted_contributions
    }

def query_customers(
    min_score: Optional[float] = None,
    max_score: Optional[float] = None,
    approval_status: Optional[str] = None,
    min_income: Optional[float] = None,
    max_debt_ratio: Optional[float] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Query customers with filters (for Analyst Agent)

    Args:
        min_score: Minimum credit score
        max_score: Maximum credit score
        approval_status: "APPROVED" or "REJECTED"
        min_income: Minimum annual income
        max_debt_ratio: Maximum debt-to-income ratio
        limit: Maximum number of results

    Returns:
        List of customer dictionaries
    """
    df = load_data()

    # Apply filters
    if min_score is not None:
        df = df[df['credit_score'] >= min_score]

    if max_score is not None:
        df = df[df['credit_score'] <= max_score]

    if approval_status is not None:
        df = df[df['approval_status'] == approval_status.upper()]

    if min_income is not None:
        df = df[df['annual_income'] >= min_income]

    if max_debt_ratio is not None:
        df = df[df['debt_to_income_ratio'] <= max_debt_ratio]

    # Limit results
    df = df.head(limit)

    return df.to_dict(orient='records')

def get_top_customers(n: int = 10, sort_by: str = "credit_score", ascending: bool = False) -> List[Dict[str, Any]]:
    """
    Get top N customers sorted by a specific metric (for Analyst Agent)

    Args:
        n: Number of customers to return
        sort_by: Column to sort by (e.g., "credit_score", "annual_income")
        ascending: Sort ascending (True) or descending (False)

    Returns:
        List of customer dictionaries
    """
    df = load_data()

    if sort_by not in df.columns:
        return {"error": f"Invalid sort field: {sort_by}"}

    df_sorted = df.sort_values(by=sort_by, ascending=ascending).head(n)

    return df_sorted.to_dict(orient='records')

def aggregate_risk_stats(group_by: Optional[str] = None) -> Dict[str, Any]:
    """
    Calculate aggregate statistics for risk analysis (for Analyst Agent)

    Args:
        group_by: Optional column to group by (e.g., "approval_status")

    Returns:
        Dictionary with aggregate statistics
    """
    df = load_data()

    if group_by and group_by in df.columns:
        # Group statistics
        grouped = df.groupby(group_by).agg({
            'credit_score': ['mean', 'median', 'std', 'min', 'max', 'count'],
            'annual_income': ['mean', 'median'],
            'debt_to_income_ratio': ['mean', 'median'],
            'num_delinquencies': ['mean', 'sum'],
        }).round(3)

        return {
            "grouped_by": group_by,
            "statistics": grouped.to_dict()
        }
    else:
        # Overall statistics
        stats = {
            "total_customers": len(df),
            "approved_count": int(df[df['approval_status'] == 'APPROVED'].shape[0]),
            "rejected_count": int(df[df['approval_status'] == 'REJECTED'].shape[0]),
            "approval_rate": round(df[df['approval_status'] == 'APPROVED'].shape[0] / len(df), 3),
            "score_stats": {
                "mean": round(df['credit_score'].mean(), 3),
                "median": round(df['credit_score'].median(), 3),
                "std": round(df['credit_score'].std(), 3),
                "min": round(df['credit_score'].min(), 3),
                "max": round(df['credit_score'].max(), 3),
            },
            "income_stats": {
                "mean": round(df['annual_income'].mean(), 2),
                "median": round(df['annual_income'].median(), 2),
            },
            "debt_ratio_stats": {
                "mean": round(df['debt_to_income_ratio'].mean(), 3),
                "median": round(df['debt_to_income_ratio'].median(), 3),
            }
        }

        return stats

def get_all_customer_ids() -> List[str]:
    """
    Get list of all customer IDs

    Returns:
        List of customer IDs
    """
    df = load_data()
    return df['customer_id'].tolist()

# ===== Helper function for testing =====
def print_customer_summary(customer_id: str):
    """Print a formatted summary of a customer (for testing)"""

    score_info = get_customer_score(customer_id)
    feature_impact = explain_feature_impact(customer_id)

    print(f"\n{'='*60}")
    print(f"CUSTOMER SUMMARY: {customer_id}")
    print(f"{'='*60}")
    print(f"Name: {score_info['customer_name']}")
    print(f"Credit Score: {score_info['credit_score']:.3f}")
    print(f"Status: {score_info['approval_status']}")
    print(f"Loan Amount: ${score_info['loan_amount']:,.2f}")

    print(f"\n--- Top 3 Contributing Factors ---")
    for i, (feature, data) in enumerate(list(feature_impact['feature_impacts'].items())[:3], 1):
        print(f"{i}. {data['friendly_name']}")
        print(f"   Value: {data['value']}")
        print(f"   Impact: {data['impact']} ({data['contribution']:+.4f})")
        print(f"   {data['explanation']}")
        print()


# ===== ANALYST AGENT TOOLS (Phase 3) =====

def query_customers_data(
    filters: Optional[Dict[str, Any]] = None,
    aggregation: Optional[str] = None,
    group_by: Optional[str] = None,
    sort_by: Optional[str] = None,
    ascending: bool = True,
    limit: int = 50
) -> Dict[str, Any]:
    """
    Query and analyze customer data with filtering, aggregation, and grouping.
    This is the primary data analysis tool for the Analyst Agent.

    Args:
        filters: Dictionary of filters to apply, e.g.:
            {"credit_score_min": 0.5, "credit_score_max": 0.7,
             "approval_status": "REJECTED", "min_income": 50000}
        aggregation: Type of aggregation (mean, median, count, sum, min, max)
        group_by: Column to group by (e.g., "approval_status")
        sort_by: Column to sort results by
        ascending: Sort order (True for ascending, False for descending)
        limit: Maximum number of rows to return

    Returns:
        Dictionary with query results and metadata
    """
    df = load_data()
    original_count = len(df)

    # Apply filters
    if filters:
        if "credit_score_min" in filters:
            df = df[df['credit_score'] >= filters["credit_score_min"]]
        if "credit_score_max" in filters:
            df = df[df['credit_score'] <= filters["credit_score_max"]]
        if "approval_status" in filters:
            df = df[df['approval_status'] == filters["approval_status"].upper()]
        if "min_income" in filters:
            df = df[df['annual_income'] >= filters["min_income"]]
        if "max_income" in filters:
            df = df[df['annual_income'] <= filters["max_income"]]
        if "min_debt_ratio" in filters:
            df = df[df['debt_to_income_ratio'] >= filters["min_debt_ratio"]]
        if "max_debt_ratio" in filters:
            df = df[df['debt_to_income_ratio'] <= filters["max_debt_ratio"]]

    filtered_count = len(df)

    # Handle aggregation with grouping
    if aggregation and group_by:
        if group_by not in df.columns:
            return {"error": f"Invalid group_by column: {group_by}"}

        # Numeric columns for aggregation
        numeric_cols = ['credit_score', 'annual_income', 'debt_to_income_ratio',
                       'num_delinquencies', 'loan_amount', 'credit_utilization']

        agg_map = {
            'mean': 'mean',
            'median': 'median',
            'count': 'count',
            'sum': 'sum',
            'min': 'min',
            'max': 'max'
        }

        if aggregation not in agg_map:
            return {"error": f"Invalid aggregation: {aggregation}"}

        grouped = df.groupby(group_by)[numeric_cols].agg(agg_map[aggregation]).round(3)

        return {
            "type": "aggregated",
            "aggregation": aggregation,
            "group_by": group_by,
            "original_count": original_count,
            "filtered_count": filtered_count,
            "results": grouped.to_dict(),
        }

    # Handle aggregation without grouping
    elif aggregation:
        numeric_cols = ['credit_score', 'annual_income', 'debt_to_income_ratio',
                       'num_delinquencies', 'loan_amount', 'credit_utilization']

        if aggregation == 'mean':
            result = df[numeric_cols].mean().round(3).to_dict()
        elif aggregation == 'median':
            result = df[numeric_cols].median().round(3).to_dict()
        elif aggregation == 'count':
            result = {"total_count": len(df)}
        elif aggregation == 'sum':
            result = df[numeric_cols].sum().round(3).to_dict()
        elif aggregation == 'min':
            result = df[numeric_cols].min().round(3).to_dict()
        elif aggregation == 'max':
            result = df[numeric_cols].max().round(3).to_dict()
        else:
            return {"error": f"Invalid aggregation: {aggregation}"}

        return {
            "type": "aggregated",
            "aggregation": aggregation,
            "original_count": original_count,
            "filtered_count": filtered_count,
            "results": result,
        }

    # Return raw data (filtered, sorted, limited)
    else:
        if sort_by and sort_by in df.columns:
            df = df.sort_values(by=sort_by, ascending=ascending)

        df_limited = df.head(limit)

        return {
            "type": "raw_data",
            "original_count": original_count,
            "filtered_count": filtered_count,
            "returned_count": len(df_limited),
            "data": df_limited.to_dict(orient='records'),
        }


def create_visualization(
    chart_type: str,
    data_filters: Optional[Dict[str, Any]] = None,
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    color_column: Optional[str] = None,
    title: Optional[str] = None,
    bins: int = 30
) -> Dict[str, Any]:
    """
    Create Plotly visualizations from customer data.
    This is the visualization tool for the Analyst Agent.

    Args:
        chart_type: Type of chart (histogram, scatter, bar, box)
        data_filters: Optional filters to apply to data before plotting
            (same format as query_customers_data)
        x_column: Column for x-axis
        y_column: Column for y-axis (not needed for histogram)
        color_column: Column to color by (optional)
        title: Chart title
        bins: Number of bins for histogram

    Returns:
        Dictionary with Plotly figure JSON and metadata
    """
    import plotly.graph_objects as go
    import plotly.express as px

    df = load_data()

    # Apply filters if provided
    if data_filters:
        if "credit_score_min" in data_filters:
            df = df[df['credit_score'] >= data_filters["credit_score_min"]]
        if "credit_score_max" in data_filters:
            df = df[df['credit_score'] <= data_filters["credit_score_max"]]
        if "approval_status" in data_filters:
            df = df[df['approval_status'] == data_filters["approval_status"].upper()]
        if "min_income" in data_filters:
            df = df[df['annual_income'] >= data_filters["min_income"]]
        if "max_income" in data_filters:
            df = df[df['annual_income'] <= data_filters["max_income"]]

    if len(df) == 0:
        return {"error": "No data matches the filters"}

    # Create visualization based on chart type
    try:
        if chart_type == "histogram":
            if not x_column:
                return {"error": "x_column required for histogram"}

            fig = px.histogram(
                df,
                x=x_column,
                color=color_column,
                nbins=bins,
                title=title or f"Distribution of {x_column}"
            )

        elif chart_type == "scatter":
            if not x_column or not y_column:
                return {"error": "x_column and y_column required for scatter plot"}

            fig = px.scatter(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                title=title or f"{y_column} vs {x_column}"
            )

        elif chart_type == "bar":
            if not x_column or not y_column:
                return {"error": "x_column and y_column required for bar chart"}

            # Aggregate data for bar chart
            df_agg = df.groupby(x_column)[y_column].mean().reset_index()

            fig = px.bar(
                df_agg,
                x=x_column,
                y=y_column,
                title=title or f"Average {y_column} by {x_column}"
            )

        elif chart_type == "box":
            if not y_column:
                return {"error": "y_column required for box plot"}

            fig = px.box(
                df,
                x=x_column,
                y=y_column,
                color=color_column,
                title=title or f"Distribution of {y_column}"
            )

        else:
            return {"error": f"Invalid chart_type: {chart_type}. Use: histogram, scatter, bar, or box"}

        # Convert to JSON
        fig_json = fig.to_json()

        return {
            "success": True,
            "chart_type": chart_type,
            "data_points": len(df),
            "figure_json": fig_json,
            "title": title or fig.layout.title.text,
        }

    except Exception as e:
        return {"error": f"Error creating visualization: {str(e)}"}
