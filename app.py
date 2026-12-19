import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st

st.set_page_config(page_title="Churn Guard | Customer Intelligence",page_icon="🧠",layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1220;color:#e5e7eb}
[data-testid="stSidebar"]{background:#111c30}
.block-container{padding-top:2rem}
h1,h2,h3{color:#f8fafc}
[data-testid="stMetric"]{background:#142238;border:1px solid #263a56;padding:16px;border-radius:14px}
div[data-testid="stMetricValue"]{color:#60a5fa}
</style>""",unsafe_allow_html=True)
BASE=Path(__file__).parent
st.title("🧠 Churn Guard")
st.caption("Customer churn prediction | Logistic Regression • Scikit-learn • Streamlit | Synthetic sample data")
model_path=BASE/"churn_model.joblib"
metrics_path=BASE/"model_metrics.json"
if not model_path.exists() or not metrics_path.exists():
    st.warning("The trained model files are missing. First run `py -3.13 train_model.py` in this project's folder.")
    st.stop()
model=joblib.load(model_path)
metrics=json.loads(metrics_path.read_text(encoding="utf-8"))
with st.sidebar:
    st.header("Customer profile")
    tenure=st.slider("Tenure (months)",1,72,12)
    charges=st.number_input("Monthly charges (₹ / units)",min_value=0.0,max_value=500.0,value=75.0,step=5.0)
    contract=st.selectbox("Contract type",["Month-to-month","One year","Two year"])
    support=st.radio("Has tech support?",["Yes","No"],horizontal=True)
    predict=st.button("Predict churn risk",type="primary",use_container_width=True)
    st.caption("Change the profile and run another prediction.")
left,right=st.columns([1.1,1])
with left:
    st.subheader("Customer risk assessment")
    st.write("Enter a customer profile in the sidebar and select **Predict churn risk**.")
    if predict:
        sample=pd.DataFrame([{"tenure_months":tenure,"monthly_charges":charges,
                              "contract":contract,"tech_support":support}])
        probability=float(model.predict_proba(sample)[0,1])
        risk="High" if probability>=.65 else ("Medium" if probability>=.35 else "Low")
        st.metric("Estimated churn probability",f"{probability:.1%}")
        st.progress(probability)
        if risk=="High":
            st.error(f"{risk} risk in this model demo")
            advice="Review service issues, explain available contract options, and consider a relevant retention conversation."
        elif risk=="Medium":
            st.warning(f"{risk} risk in this model demo")
            advice="Monitor customer feedback and check whether support needs are being met."
        else:
            st.success(f"{risk} risk in this model demo")
            advice="Continue normal customer support and monitor changes over time."
        st.markdown("**Suggested follow-up**")
        st.write(advice)
        st.caption("This is a model estimate, not a certainty or a real customer decision.")
    else:
        st.info("No prediction yet. Adjust the customer profile and click the button.")
with right:
    st.subheader("Model evaluation")
    cols=st.columns(4)
    cols[0].metric("Accuracy",f"{metrics['accuracy']:.1%}")
    cols[1].metric("Precision",f"{metrics['precision']:.1%}")
    cols[2].metric("Recall",f"{metrics['recall']:.1%}")
    cols[3].metric("F1 score",f"{metrics['f1']:.1%}")
    st.metric("ROC-AUC",f"{metrics['roc_auc']:.3f}")
    cm=metrics["confusion_matrix"]
    fig=px.imshow(cm,text_auto=True,x=["Predicted stay","Predicted churn"],
                  y=["Actual stay","Actual churn"],color_continuous_scale="Blues",
                  aspect="auto",template="plotly_dark",title="Confusion matrix")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
st.divider()
st.subheader("What the model learned from")
data=pd.read_csv(BASE/"data"/"customer_churn.csv")
a,b,c=st.columns(3)
a.metric("Sample customers",f"{len(data):,}")
b.metric("Churned in sample",f"{int(data.churn.sum()):,}")
c.metric("Churn rate in sample",f"{data.churn.mean():.1%}")
fig=px.histogram(data,x="tenure_months",color=data.churn.map({0:"Stayed",1:"Churned"}),
                 barmode="overlay",opacity=.75,template="plotly_dark",
                 labels={"color":"Customer outcome","tenure_months":"Tenure (months)"},
                 title="Customer tenure distribution")
fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig,use_container_width=True)
st.dataframe(data.head(20),use_container_width=True,hide_index=True)
st.caption(f"Evaluation used a held-out test set of {metrics['test_rows']} rows. Synthetic sample data only; not validated for real customer retention decisions.")
