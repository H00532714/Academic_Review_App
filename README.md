# Academic Review | Student performance
A CDS 3513 end-of-term review app based on FINAL.docx. Random Forest is the only classifier used by the app. The fitted model and aggregate dashboard data are included.

## Run
Extract the ZIP and open a terminal inside Academic_Review_App. Use Python 3.12.
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
For Streamlit Community Cloud, keep the files together and select app.py as the entrypoint (Academic_Review_App/app.py if the folder is retained). The app takes one profile at a time and requires no dataset upload. The project theme is in .streamlit/config.toml.

## Demonstration
Classify a sample using its exam score and other recorded attributes. Open Academic dashboard to filter the eight KPIs and four charts by grade. On Model results, the first panel reports the AI Studio evidence from FINAL.docx. The second panel gives the Python model’s measured ten-fold validation results. About the project introduces the advising question, data preparation, success criteria and outcome definition.

## Model and scope
Of 30 original columns, 29 are inputs (including Student_ID and Final_Exam_Score) and Performance_Category is the training label and classification output. The Python pipeline uses 100 trees, depth 10, entropy splits, and one-hot categorical encoding. It is trained after ten-fold shuffled stratified validation (seed 2001). Its confusion matrix and figures are reported separately from the AI Studio gain-ratio implementation. The 200 added records reuse existing profiles, and the observed labels follow final exam score bands. The project describes post-exam outcomes.

## Optional rebuild
Run `python training.py "Student_Performance_Cleaned(1).csv"` to regenerate the Random Forest, profile metadata, Python confusion matrix and aggregate data. The fixed AI Studio results and the project interpretation refer to the supplied final report.
