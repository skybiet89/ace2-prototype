
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Import model training if models don't exist
from model_training import prepare_and_train_model

@st.cache_resource
def load_or_create_model():
    """Load existing model or create new one"""
    try:
        if (os.path.exists('model.pkl') and 
            os.path.exists('encoders.pkl') and 
            os.path.exists('feature_columns.pkl')):

            model = joblib.load('model.pkl')
            encoders = joblib.load('encoders.pkl')
            feature_columns = joblib.load('feature_columns.pkl')
            st.success("✅ Model loaded successfully!")
            return model, encoders, feature_columns
        else:
            st.info("🔄 Training new model... This may take a moment.")
            model, encoders, feature_columns = prepare_and_train_model()
            st.success("✅ Model trained successfully!")
            return model, encoders, feature_columns
    except Exception as e:
        st.error(f"Error loading/creating model: {e}")
        return None, None, None

def predict_marketing_action(customer_data, model, encoders, feature_columns):
    """Predict marketing action for a customer"""
    try:
        # Create dataframe
        customer_df = pd.DataFrame([customer_data])

        # Encode categorical variables
        customer_df['City_Encoded'] = encoders['city_encoder'].transform([customer_data['Type of City']])[0]
        customer_df['Action_Encoded'] = encoders['action_encoder'].transform([customer_data['Recent Action']])[0]
        customer_df['Category_Encoded'] = encoders['category_encoder'].transform([customer_data['Top Category']])[0]
        customer_df['Device_Encoded'] = encoders['device_encoder'].transform([customer_data['Primary Device']])[0]
        customer_df['Locale_Encoded'] = encoders['locale_encoder'].transform([customer_data['Locale']])[0]

        # Select features
        X_customer = customer_df[feature_columns]

        # Make prediction
        prediction = model.predict(X_customer)[0]
        prediction_proba = model.predict_proba(X_customer)[0]

        # Get top 5 predictions with probabilities
        top_indices = prediction_proba.argsort()[-5:][::-1]
        top_predictions = [(model.classes_[i], prediction_proba[i]) for i in top_indices]

        return prediction, top_predictions
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None

def create_confidence_chart(top_predictions):
    """Create confidence score chart"""
    actions = [action for action, prob in top_predictions]
    probabilities = [prob * 100 for action, prob in top_predictions]

    fig = px.bar(
        x=probabilities,
        y=actions,
        orientation='h',
        title="Marketing Action Confidence Scores",
        labels={'x': 'Confidence (%)', 'y': 'Marketing Actions'},
        color=probabilities,
        color_continuous_scale='viridis',
        height=400
    )

    fig.update_layout(
        showlegend=False,
        yaxis={'categoryorder': 'total ascending'},
        xaxis_title="Confidence Score (%)",
        yaxis_title="Marketing Actions"
    )

    return fig

def main():
    st.set_page_config(
        page_title="Marketing Action Predictor",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Page header
    st.title("🎯 AI Marketing Action Predictor")
    st.markdown("**Powered by Machine Learning | Get personalized marketing recommendations for your customers**")

    # Load model
    model, encoders, feature_columns = load_or_create_model()

    if model is None:
        st.error("Failed to load or create model. Please check the logs.")
        return

    # Sidebar for input
    st.sidebar.markdown("## 📋 Customer Information")

    with st.sidebar:
        st.markdown("### 👤 Demographics")
        age = st.slider("Age", 16, 58, 30)
        city_type = st.selectbox("City Type", ['Tier 1', 'Tier 2', 'Tier 3', 'Tier 4'])
        device = st.selectbox("Primary Device", ['Mobile', 'Desktop', 'Tablet'])
        locale = st.selectbox("Locale", ['en_US', 'en_GB', 'es_ES', 'fr_FR', 'de_DE'])

        st.markdown("### 📱 Behavior")
        recent_action = st.selectbox("Recent Action", [
            'cart abandonment', 'not visiting the app', 
            'not adding to cart', 'wrote a bad review'
        ])

        top_category = st.selectbox("Top Category", [
            'Electronics', 'Fashion', 'Home & Kitchen', 
            'Health', 'Sports', 'Beauty'
        ])

        st.markdown("### 📊 Engagement Rates")
        email_open_rate = st.slider("Email Open Rate", 0.0, 1.0, 0.5, 0.01)
        push_ctr = st.slider("Push Notification CTR", 0.0, 1.0, 0.5, 0.01)
        chat_engagement = st.slider("Chat Engagement Rate", 0.0, 1.0, 0.5, 0.01)
        coupon_redemption = st.slider("Coupon Redemption Rate", 0.0, 1.0, 0.5, 0.01)

    # Main content area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 💰 Purchase Behavior")
        aov = st.number_input("Average Order Value ($)", 200, 10000, 3000)
        frequency = st.number_input("Purchase Frequency", 1, 50, 10)
        monetary = st.number_input("Total Monetary Value ($)", 100, 20000, 5000)
        recency = st.number_input("Days Since Last Purchase", 1, 365, 30)

        st.markdown("### 📱 App Usage")
        time_on_app = st.number_input("Time on App (min/day)", 5, 180, 60)
        pages_per_session = st.number_input("Pages per Session", 1.0, 20.0, 5.0, 0.1)
        session_duration = st.number_input("Session Duration (min)", 1.0, 20.0, 8.0, 0.1)

    with col2:
        st.markdown("### 📈 Customer Metrics")
        cltv = st.number_input("Customer Lifetime Value ($)", 50.0, 5000.0, 2000.0)
        product_views = st.number_input("Product Views per Session", 1, 10, 3)
        discount_threshold = st.selectbox("Discount Threshold (%)", [5, 10, 15, 20, 25, 30], index=2)
        churn_risk = st.slider("Churn Risk Score", 0.0, 1.0, 0.3, 0.01)

    # Create customer data dictionary
    customer_data = {
        'Age of Buyer': age,
        'Average Order Value': aov,
        'Time Spent on App per Day (minutes)': time_on_app,
        'Recency (days)': recency,
        'Frequency (purchases)': frequency,
        'Monetary (spend)': monetary,
        'Email Open Rate': email_open_rate,
        'Push CTR': push_ctr,
        'Coupon Redemption Rate': coupon_redemption,
        'Chat Engagement Rate': chat_engagement,
        'CLTV': cltv,
        'Pages per Session': pages_per_session,
        'Avg Session Duration (min)': session_duration,
        'Product Views': product_views,
        'Discount Threshold (%)': discount_threshold,
        'Churn Risk': churn_risk,
        'Type of City': city_type,
        'Recent Action': recent_action,
        'Top Category': top_category,
        'Primary Device': device,
        'Locale': locale
    }

    # Prediction section
    st.markdown("---")
    if st.button("🔮 Generate Marketing Recommendation", type="primary", use_container_width=True):
        with st.spinner("Analyzing customer data..."):
            prediction, top_predictions = predict_marketing_action(customer_data, model, encoders, feature_columns)

            if prediction and top_predictions:
                st.success("✅ Analysis Complete!")

                # Main recommendation
                st.markdown("## 🎯 Recommended Marketing Action")
                st.markdown(f"### **{prediction}**")
                st.markdown(f"**Confidence:** {top_predictions[0][1]:.1%}")

                # Charts and detailed analysis
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown("### 📊 All Recommendations")
                    fig = create_confidence_chart(top_predictions)
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown("### ⚠️ Customer Metrics")
                    st.metric("Churn Risk", f"{churn_risk:.1%}")

                    engagement_score = (email_open_rate + push_ctr + chat_engagement) / 3
                    st.metric("Engagement Score", f"{engagement_score:.1%}")

                    value_tier = "High" if cltv > 3000 else "Medium" if cltv > 1500 else "Low"
                    st.metric("Customer Value", value_tier)

                    urgency = "High" if recency > 60 else "Medium" if recency > 30 else "Low"
                    st.metric("Action Urgency", urgency)

                # Detailed recommendations table
                st.markdown("### 📋 Detailed Action Plan")
                recommendations_df = pd.DataFrame(top_predictions, columns=['Marketing Action', 'Confidence'])
                recommendations_df['Confidence'] = recommendations_df['Confidence'].apply(lambda x: f"{x:.1%}")
                recommendations_df['Priority'] = ['🥇 High', '🥈 Medium', '🥉 Low', '📋 Alternative', '📋 Alternative'][:len(recommendations_df)]
                recommendations_df.index = range(1, len(recommendations_df) + 1)

                st.dataframe(recommendations_df, use_container_width=True)

                # Action guidelines
                st.markdown("### 📖 Implementation Guidelines")
                action_guidelines = {
                    "Discount Coupon Email": "📧 Send personalized discount offers via email to price-sensitive customers within 24 hours",
                    "Push Notification Reminder": "📱 Send push notification for cart abandonment or re-engagement within 2 hours",
                    "Personalized Email Recommendations": "🎯 Send product recommendations based on browsing history and preferences",
                    "Proactive Chat Support": "💬 Initiate chat for customers who wrote bad reviews or need assistance",
                    "VIP Exclusive Offer": "👑 Provide special treatment and exclusive offers for high-value customers",
                    "Win-back Campaign": "🎪 Launch multi-channel campaign for high churn risk customers",
                    "SMS Reactivation": "📱 Use SMS for customers who don't respond to email or push notifications",
                    "Manager Follow-up Call": "☎️ Personal call from manager for VIP customers with issues"
                }

                if prediction in action_guidelines:
                    st.info(f"💡 **Implementation Tip**: {action_guidelines[prediction]}")

    # Footer
    st.markdown("---")
    st.markdown("🤖 **Powered by Machine Learning** | Built for ACE Platform | Transform your marketing from reactive to predictive")

if __name__ == "__main__":
    main()
