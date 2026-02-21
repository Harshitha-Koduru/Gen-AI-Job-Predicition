# Gen AI Job Market Analysis (2023–2024)

> Analyzed 6,000+ AI/ML job postings and salary records across 2023–2024 using Python (Pandas, Plotly, Scikit-learn). Identified post-ChatGPT role emergence trends, salary growth patterns, and built an interactive Streamlit dashboard with a salary predictor.

---

## Project Structure

```
gen-ai-job-predictions/
│
├── DS-salary-2023/           # Raw 2023 salary data
├── DS-salary-2024/           # Raw 2024 salary data
├── DS-job-posting-2024/      # LinkedIn job postings + skills
│
├── data/
│   └── processed/            # Cleaned, merged outputs
│
├── models/                   # Saved ML model artifacts
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_salary_analysis.ipynb
│   ├── 04_skills_analysis.ipynb
│   └── 05_predictive_model.ipynb
│
├── app.py                    # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Datasets

| Dataset | Source | Rows | Description |
|---------|--------|------|-------------|
| DS Salaries 2023 | Kaggle | ~3,755 | Salary by role, experience, location (pre-ChatGPT era) |
| DS Salaries 2024 | Kaggle | ~14,838 | Year-over-year comparison (post-ChatGPT boom) |
| Job Postings 2024 | Kaggle / LinkedIn | ~10,000+ | Live job titles, companies, job levels |
| Job Skills 2024 | Kaggle / LinkedIn | ~10,000+ | Comma-separated skill tags per posting |

---

## Analysis Chapters

| Notebook | Chapter | What it covers |
|----------|---------|----------------|
| `01` | Data Cleaning | Merge 2023+2024, standardize codes, role categorization |
| `02` | EDA | Role distribution, remote trends, geographic breakdown |
| `03` | Salary Analysis | YoY growth, experience premium, remote salary uplift |
| `04` | Skills Analysis | In-demand skills, word cloud, GenAI role surge |
| `05` | Predictive Model | Random Forest salary predictor, feature importance |

---

## Key Findings

- **GenAI / LLM roles** saw the highest salary growth YoY after ChatGPT's release
- **Senior-level roles in the US** pay ~3x more than entry-level
- **Remote roles** command a measurable salary premium over onsite equivalents
- **Python, SQL, PyTorch, and TensorFlow** appear in the majority of 2024 job postings
- **MLOps and AI Engineer** roles grew significantly in count from 2023 to 2024

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks in order (01 → 05)
jupyter notebook

# Launch Streamlit dashboard (after running notebooks to generate processed data)
streamlit run app.py
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Static charts |
| `plotly` | Interactive charts + choropleth map |
| `scikit-learn` | Salary predictor model |
| `wordcloud` | Skills word cloud |
| `streamlit` | Interactive dashboard |
| `joblib` | Model serialization |

---

## Resume Line

> "Analyzed 6,000+ AI/ML job postings and salary records across 2023–2024 using Python (Pandas, Plotly, Scikit-learn). Identified post-ChatGPT role emergence trends, salary growth patterns, and built an interactive Streamlit dashboard with a salary predictor."
