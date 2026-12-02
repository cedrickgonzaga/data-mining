# Hospital Re-admission Risk Classification Using Patient Records

A Python-based data mining project that classifies whether a patient will be readmitted within 30 days using hospital patient records.

## 1. Project Requirements

Before running the project, make sure you have installed:

- [Git](https://git-scm.com/downloads)
- [Python 3](https://www.python.org/downloads/)
- [Visual Studio Code](https://code.visualstudio.com/) (recommended)

During Python installation on Windows, make sure to check **Add Python to PATH**.

## 2. Clone the Repository

Open PowerShell, Command Prompt, or the VS Code terminal.

Navigate to the directory where you want to store the project.

```powershell
cd Documents
```

Clone the repository:

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project folder:

```powershell
cd hospital-readmission-project
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual GitHub repository URL.

## 3. Open the Project in VS Code

Run:

```powershell
code .
```

Alternatively, open VS Code manually and select the cloned project folder.

## 4. Create a Python Virtual Environment

A virtual environment keeps the project's Python dependencies separate from other Python projects on your computer.

In the VS Code terminal, run:

```powershell
python -m venv .venv
```

This creates a `.venv` folder inside the project directory.

## 5. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Windows Command Prompt (CMD):

```cmd
.venv\Scripts\activate.bat
```

After activation, your terminal should display `(.venv)` before the command prompt.

Example:

```text
(.venv) PS C:\Users\YourName\Documents\hospital-readmission-project>
```

**Note:** If PowerShell blocks script execution, run this command in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.venv\Scripts\Activate.ps1
```

## 6. Install Project Dependencies

Make sure your virtual environment is activated.

Run:

```powershell
python -m pip install -r requirements.txt
```

This automatically installs the Python libraries required by the project.

You do not need to install each library individually.

## 7. Select the Python Interpreter in VS Code

1. Press `Ctrl + Shift + P`.
2. Search for `Python: Select Interpreter`.
3. Select the interpreter located inside the project's `.venv` folder.
4. Open a new terminal if necessary.

This ensures VS Code uses the project's virtual environment.

## 8. Run the Program

Before running the program, make sure the dataset CSV file is located in the project root directory, alongside the Python script.

Expected project structure:

```text
hospital-readmission-project/
│
├── .venv/
├── project_outputs/
├── hospital_operations_dataset.csv
├── hospital_readmission_project.py
├── requirements.txt
├── .gitignore
└── README.md
```

Run the program:

```powershell
python hospital_readmission_project.py
```

The program will load the dataset, perform preprocessing and exploratory data analysis, train the classification models, evaluate their performance, and save generated outputs.

## 9. Generated Files

After running the program, generated results are saved in the `project_outputs/` directory.

These may include:

- Data inspection results
- Data preprocessing summaries
- Exploratory data analysis graphs
- Statistical analysis results
- Model evaluation reports
- Confusion matrices
- Model comparison results
- Saved machine learning models

The exact generated files depend on the program execution.

## 10. Troubleshooting

### Python is not recognized

If Windows displays:

```text
'python' is not recognized as an internal or external command
```

Reinstall Python and make sure **Add Python to PATH** is enabled.

You can also try:

```powershell
py --version
```

If the `py` command works, use `py` instead of `python` when creating the virtual environment.

### ModuleNotFoundError

If you encounter an error such as:

```text
ModuleNotFoundError: No module named 'pandas'
```

Make sure your virtual environment is activated, then run:

```powershell
python -m pip install -r requirements.txt
```

### Dataset file not found

If the program cannot locate the CSV file, check that:

- The CSV file is present in the project root directory.
- Its filename is exactly `hospital_operations_dataset.csv`.
- You are running the Python script from the project root directory.

## 11. Important Notes

- Do not upload your `.venv` folder to GitHub.
- Do not manually modify the original dataset unless instructed.
- Keep `requirements.txt` updated when project dependencies change.
- Each group member must create their own virtual environment.
- The project uses a synthetic dataset for academic purposes. Its predictions should not be treated as actual clinical recommendations.

---

**Project:** Hospital Re-admission Risk Classification Using Patient Records  
**Programming Language:** Python  
**Purpose:** Fundamentals of Data Mining 1 – Academic Final Project
