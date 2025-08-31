
import pandas as pd
import numpy as np
import random
import string
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import os

def generate_customer_data(n_customers=1000):
    """Generate synthetic customer data for training"""
    random.seed(42)
    np.random.seed(42)

    data = []

    for i in range(n_customers):
        # Generate basic customer data
        customer = {
            'ID': random.randint(100000, 999999),
            'Age of Buyer': random.randint(16, 58),
            'Type of City': random.choice(['Tier 1', 'Tier 2', 'Tier 3', 'Tier 4']),
            'Average Order Value': random.randint(200, 10000),
            'Recent Action': random.choice(['cart abandonment', 'not visiting the app', 'not adding to cart', 'wrote a bad review']),
            'Time Spent on App per Day (minutes)': random.randint(5, 180),
            'Email': f"user{i}@example.com",
            'Most Active Time of User on Mobile': f"{random.randint(1,12)}:00 {random.choice(['AM','PM'])} - {random.randint(1,12)}:00 {random.choice(['AM','PM'])}",
            'Recency (days)': random.randint(1, 365),
            'Frequency (purchases)': random.randint(1, 50),
            'Monetary (spend)': random.randint(100, 20000),
            'Email Open Rate': round(random.random(), 2),
            'Push CTR': round(random.random(), 2),
            'Coupon Redemption Rate': round(random.random(), 2),
            'Chat Engagement Rate': round(random.random(), 2),
            'Top Category': random.choice(['Electronics', 'Fashion', 'Home & Kitchen', 'Health', 'Sports', 'Beauty']),
            'Primary Device': random.choice(['Mobile', 'Desktop', 'Tablet']),
            'Locale': random.choice(['en_US', 'en_GB', 'es_ES', 'fr_FR', 'de_DE']),
            'CLTV': round(random.uniform(50, 5000), 2),
            'Pages per Session': round(random.uniform(1, 20), 1),
            'Avg Session Duration (min)': round(random.uniform(1, 20), 1),
            'Product Views': random.randint(1, 10),
            'Discount Threshold (%)': random.choice([5, 10, 15, 20, 25, 30]),
            'Churn Risk': round(random.random(), 2)
        }
        data.append(customer)

    return pd.DataFrame(data)

def get_marketing_suggestion(row):
    """Determine marketing suggestion based on customer profile"""
    recent_action = row['Recent Action']
    email_open_rate = row['Email Open Rate']
    push_ctr = row['Push CTR']
    chat_engagement = row['Chat Engagement Rate']
    coupon_redemption = row['Coupon Redemption Rate']
    churn_risk = row['Churn Risk']
    cltv = row['CLTV']
    recency = row['Recency (days)']
    frequency = row['Frequency (purchases)']

    # High-value customer logic
    if cltv > 4000 and frequency > 30:
        if churn_risk > 0.7:
            return 'VIP Retention Call'
        elif recent_action == 'wrote a bad review':
            return 'Personal Apology Email'
        else:
            return 'VIP Exclusive Offer'

    # Cart abandonment logic
    if recent_action == 'cart abandonment':
        if coupon_redemption > 0.7:
            return 'Discount Coupon Email'
        elif push_ctr > 0.5:
            return 'Push Notification Reminder'
        else:
            return 'Abandoned Cart Email'

    # Not visiting app logic
    if recent_action == 'not visiting the app':
        if churn_risk > 0.8:
            return 'Win-back Campaign'
        elif push_ctr > 0.6:
            return 'Re-engagement Push'
        elif email_open_rate > 0.6:
            return 'Comeback Email Offer'
        else:
            return 'SMS Reactivation'

    # Bad review logic
    if recent_action == 'wrote a bad review':
        if chat_engagement > 0.7:
            return 'Proactive Chat Support'
        elif cltv > 2000:
            return 'Manager Follow-up Call'
        else:
            return 'Feedback Email Survey'

    # Not adding to cart logic
    if recent_action == 'not adding to cart':
        if email_open_rate > 0.7:
            return 'Personalized Email Recommendations'
        elif push_ctr > 0.7:
            return 'Product Suggestion Push'
        elif coupon_redemption > 0.6:
            return 'First Purchase Discount'
        else:
            return 'Browsing Behavior Email'

    # High churn risk customers
    if churn_risk > 0.8:
        return 'Urgent Retention Campaign'

    # High engagement customers
    if email_open_rate > 0.8 and push_ctr > 0.8:
        return 'Cross-sell Campaign'

    # Default low engagement
    if email_open_rate < 0.3 and push_ctr < 0.3:
        return 'Multi-channel Re-engagement'

    # Regular engagement maintenance
    return 'Regular Newsletter'

def prepare_and_train_model():
    """Generate data, prepare features, and train the model"""
    print("Generating customer data...")
    df = generate_customer_data(1000)

    print("Adding marketing suggestions...")
    df['Marketing Suggestion'] = df.apply(get_marketing_suggestion, axis=1)

    print("Preparing features for ML...")
    # Select numerical features
    feature_columns = [
        'Age of Buyer', 'Average Order Value', 'Time Spent on App per Day (minutes)', 
        'Recency (days)', 'Frequency (purchases)', 'Monetary (spend)',
        'Email Open Rate', 'Push CTR', 'Coupon Redemption Rate', 'Chat Engagement Rate',
        'CLTV', 'Pages per Session', 'Avg Session Duration (min)', 'Product Views',
        'Discount Threshold (%)', 'Churn Risk'
    ]

    # Encode categorical variables
    le_city = LabelEncoder()
    le_action = LabelEncoder()
    le_category = LabelEncoder()
    le_device = LabelEncoder()
    le_locale = LabelEncoder()

    df['City_Encoded'] = le_city.fit_transform(df['Type of City'])
    df['Action_Encoded'] = le_action.fit_transform(df['Recent Action'])
    df['Category_Encoded'] = le_category.fit_transform(df['Top Category'])
    df['Device_Encoded'] = le_device.fit_transform(df['Primary Device'])
    df['Locale_Encoded'] = le_locale.fit_transform(df['Locale'])

    # Add encoded features
    feature_columns.extend(['City_Encoded', 'Action_Encoded', 'Category_Encoded', 'Device_Encoded', 'Locale_Encoded'])

    # Prepare data
    X = df[feature_columns]
    y = df['Marketing Suggestion']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.3f}")

    # Save model and encoders
    print("Saving model and encoders...")
    joblib.dump(model, 'model.pkl')

    encoders_dict = {
        'city_encoder': le_city,
        'action_encoder': le_action,
        'category_encoder': le_category,
        'device_encoder': le_device,
        'locale_encoder': le_locale
    }
    joblib.dump(encoders_dict, 'encoders.pkl')
    joblib.dump(feature_columns, 'feature_columns.pkl')

    print("✅ Model training completed!")
    return model, encoders_dict, feature_columns

if __name__ == "__main__":
    prepare_and_train_model()
