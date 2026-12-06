from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Academic Review", page_icon="📘", layout="wide")


@st.cache_resource
def resources():
    return (joblib.load(ROOT / "random_forest.joblib"),
            json.loads((ROOT / "student_metadata.json").read_text()),
            pd.read_csv(ROOT / "cohort.csv"))


forest, meta, cohort = resources()
classes = meta["classes"]
groups = {
    "Academic results": ["Final_Exam_Score", "Previous_GPA", "Current_GPA", "Math_Score", "Science_Score", "English_Score", "Computer_Score"],
    "Engagement": ["Grade_Level", "Attendance_Rate", "Homework_Completion_Rate", "Study_Hours_Per_Week", "Participation_Score", "Absences", "Extracurricular_Activities"],
    "Support and context": ["Tutoring", "Internet_Access", "Device_Availability", "Motivation_Level", "Stress_Level", "Sleep_Hours", "Physical_Activity_Hours", "Screen_Time_Hours", "Learning_Disability", "Student_ID", "Age", "Gender", "School_Type", "Parent_Education", "Family_Income_Level"]
}

st.markdown("""<style>
.block-container {max-width:1160px;padding-top:2.2rem}
h1,h2,h3 {letter-spacing:-.025em}
div[data-testid="stMetric"] {border-top:3px solid #478B77;background:#F2F5EE;padding:12px 16px;border-radius:5px}
[data-testid="stSidebar"] {border-right:1px solid #CDD9D0}
[data-testid="stForm"] {background:#FFF;border:1px solid #D4DED5}
</style>""", unsafe_allow_html=True)

def heading(title, description):
    st.title(title)
    st.write(description)
    st.divider()


def predict_page():
    heading("Classify a student profile", "Use a sample or enter end-of-term results. Random Forest assigns one of four recorded performance categories.")
    sample = st.selectbox("Starting profile", list(meta["samples"]))
    if st.session_state.get("active_sample") != sample:
        for k,v in meta["samples"][sample].items():
            st.session_state["field_"+k] = v
        st.session_state["active_sample"] = sample
    values = {}
    with st.form("student"):
        for i,(title,fields) in enumerate(groups.items()):
            with st.expander(title, expanded=i==0):
                cols = st.columns(3)
                for j,k in enumerate(fields):
                    spec = meta["fields"][k]
                    args = dict(label=k.replace("_"," "),key="field_"+k)
                    if spec["type"]=="category":
                        v=cols[j%3].selectbox(**args, options=spec["options"])
                    else:
                        cast=int if spec["type"]=="integer" else float
                        v=cols[j%3].number_input(**args, min_value=cast(spec["min"]), max_value=cast(spec["max"]), step=1 if cast is int else 0.01)
                    values[k]=v
        submit=st.form_submit_button("Classify profile",type="primary")
    if submit:
        x=pd.DataFrame([values],columns=list(meta["fields"]))

        category = str(forest.predict(x)[0])
        with st.container(border=True):
            st.subheader("Classification result")
            col1, col2, col3 = st.columns(3)
            col1.metric("Performance category", category)
            col2.metric("Final exam score", str(values["Final_Exam_Score"]))
            col3.metric("Grade level", values["Grade_Level"])
            st.caption("The exam score is already known. Use this result for an end-of-term academic review.")

def evidence():
    heading("Random Forest results", "Our report selected Random Forest because it achieved the highest accuracy and the strongest Poor-class F1 among the four models evaluated.")
    st.subheader("AI Studio • reported cross-validation")
    for col,(label,value) in zip(st.columns(4),[("Accuracy","99.98%"),("Poor recall","100%"),("Poor precision","94.87%"),("Poor F1","97.37%")]):
        col.metric(label,value)
    st.write("AI Studio correctly classified 10,198 of 10,200 records. It identified all 37 recorded Poor outcomes and also classified two Average records as Poor.")
    st.subheader("Python app • independent cross-validation")
    cm=np.asarray(meta["validation"])
    correct=int(np.trace(cm)); found=int(cm[0,0]); actual=int(cm[0].sum())
    st.write(f"The packaged forest correctly classified {correct:,} of {cm.sum():,} held-out records ({correct/cm.sum():.2%}) and identified {found} of {actual} Poor outcomes ({found/actual:.2%} recall).")
    st.caption("The Python forest uses 100 trees, maximum depth 10, entropy splits and one-hot encoding. AI Studio used gain-ratio splits. The two implementations and fold assignments can yield different results.")
    with st.expander("Python confusion matrix"):
        st.write("Rows show actual outcomes. Columns show predictions.")
        st.table(pd.DataFrame(cm,index=pd.Index(classes,name="Actual"),columns=classes))

def dashboard():
    heading("Academic performance review", "Select a grade to explore outcomes and engagement in the cleaned cohort.")
    grade=st.selectbox("Grade selection",["All grades","Grade 9","Grade 10","Grade 11","Grade 12"])
    data=cohort if grade=="All grades" else cohort.loc[cohort.Grade_Level==grade]
    g=data.groupby("Performance_Category").sum(numeric_only=True).reindex(classes,fill_value=0)
    n=g.Records.sum(); poor=g.loc["Poor","Records"]
    metrics=[("Records in selected group",f"{n:,}"),("Poor outcomes",str(poor)),("Poor outcome rate",f"{poor/n:.2%}"),("Excellent outcome rate",f"{g.loc['Excellent','Records']/n:.2%}"),
             ("Mean exam score",f"{g.Exam.sum()/n:.2f}"),("Attendance",f"{g.Attendance.sum()/n:.2f}%"),("Homework completion",f"{g.Homework.sum()/n:.2f}%"),("Weekly study hours",f"{g.Study.sum()/n:.2f}")]
    for offset in (0,4):
        for col,(label,value) in zip(st.columns(4),metrics[offset:offset+4]):col.metric(label,value)
    st.caption("The full dataset contains 10,000 original records and 200 simulated cleaning-practice records.")
    a,b=st.columns(2)
    a.subheader("Performance categories")
    a.bar_chart(g.Records,sort=False,color="#15695F")
    by_grade=data[data.Performance_Category=="Poor"].set_index("Grade_Level").Records
    b.subheader("Poor outcomes by grade")
    b.bar_chart(by_grade,sort=False,color="#A25A3E")
    c,d=st.columns(2)
    c.subheader("Attendance by outcome")
    c.bar_chart((g.Attendance/g.Records).rename("Attendance (%)"),sort=False,color="#37768A")
    d.subheader("Homework by outcome")
    d.bar_chart((g.Homework/g.Records).rename("Homework completion (%)"),sort=False,color="#769043")
    with st.expander("Three findings from the full cohort"):
        st.write("**Overall outcomes.** Of 10,200 records, 37 have a Poor outcome (0.36%).")
        st.write("**Homework completion.** The Poor group averaged 57.17% completion and the Excellent group averaged 77.66%. Advisers can explore barriers to completing assignments.")
        st.write("**Grade-level review.** Grade 11 accounted for 11 Poor outcomes among 2,539 records (0.43%). Compare both counts and rates before planning follow-up.")


def about():
    heading("About the project", "Our CDS 3513 group used CRISP-DM to study recorded student performance and support academic advisers during end-of-term review.")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("The advising question")
            st.write("How are final outcomes distributed across grades, and what do attendance and homework patterns suggest an adviser should review? We use cohort summaries to identify questions for follow-up.")
        with st.container(border=True):
            st.subheader("How we prepared the data")
            st.write("We retained 10,200 records, including 200 simulated cleaning-practice records. We checked duplicates, replaced impossible measurements with missing values, filled numeric blanks with column means, used the mode for tutoring, and standardized category labels.")
    with right:
        with st.container(border=True):
            st.subheader("Why the form has 29 inputs")
            st.write("The cleaned file has 30 columns. During training we use 29 fields as inputs and Performance_Category as the known answer. For a new profile, that 30th field is the model’s output: Poor, Average, Good or Excellent.")
        with st.container(border=True):
            st.subheader("Why we selected Random Forest")
            st.write("Our criteria were to exceed the 44.40% majority-class baseline and identify some Poor outcomes. Several models met these minimums. Random Forest led the reported comparison and found all 37 Poor outcomes in AI Studio.")
    st.subheader("What the classification means")
    st.write("Final_Exam_Score is available to the model. In the data, the four performance categories correspond to exam-score bands with boundaries at 50, 70 and 85. We use the prototype to interpret completed results. An early-warning application would require a separate model and evaluation using information available before the exam.")

st.sidebar.title("Academic Review")
st.sidebar.caption("CDS 3513 · Student performance")
pages = {"Classify a profile":predict_page, "Academic dashboard":dashboard, "Model results":evidence, "About the project":about}
page=st.sidebar.radio("Navigation",list(pages))
pages[page]()
