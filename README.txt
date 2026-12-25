# Phishing Email Detector

## 1. What it does
Takes the text of an email or a link and labels it **Phishing** or **Safe**.
Built with Python and Scikit-learn.

## 2. Files
| File | Purpose |
|---|---|
| `check.py` | Check an email or link. Run this one. |
| `phishing_detector.py` | Model, training, accuracy and confusion matrix |
| `START.bat` | Double-click launcher for Windows |
| `README.md` | This guide |

## 3. Requirements
- Python 3.9 or newer (python.org). Tick **Add Python to PATH** during installation.
- Internet the first time, to download the libraries.

## 4. How to run

### Option A: Double-click (Windows)
1. Right-click the ZIP and choose **Extract All**.
2. Double-click `START.bat`.

### Option B: VS Code
1. Open the `Phishing_Detector` folder with **File > Open Folder**.
2. Install the **Python** extension (by Microsoft).
3. Open **Terminal > New Terminal**.
4. First time only: `python -m pip install scikit-learn pandas numpy matplotlib joblib`
5. Then: `python check.py`

On Mac/Linux, use `python3` instead of `python`.

## 5. How to use
- When asked, paste an email (on one line) or a link and press Enter.
- You get a result and a **phishing score** from 0 to 1. A score of 0.5 or higher means Phishing.
- Type `q` to quit.

## 6. Accuracy and confusion matrix
Run `python phishing_detector.py`. It creates `confusion_matrix.png` and `phishing_model.joblib`.

| | Predicted Safe | Predicted Phishing |
|---|---|---|
| **Actual Safe** | Correct | False alarm |
| **Actual Phishing** | Missed phishing | Correct |

## 7. How it works
1. **Text:** TF-IDF turns words into numbers.
2. **Features:** link count, `http`, IP addresses, short links, endings such as `.xyz`, urgent words (verify, suspended), capital letters and `!`.
3. **Model:** Logistic Regression combines these to decide.

## 8. Using your own dataset
Prepare a CSV with two columns: `text` and `label` (1 = phishing, 0 = safe).

`python phishing_detector.py --data emails.csv`

Note: `check.py` still trains on the demo data, not on your CSV.

## 9. Common errors
| Error | Fix |
|---|---|
| `python is not recognized` | Reinstall Python with PATH ticked |
| `No module named sklearn` | Run the pip command in section 4 |
| `No such file` | Open the terminal in the project folder |
| `Cannot edit in read-only editor` | Type in the **Terminal** tab, not the Output tab |

## 10. Limitations
- The demo data is made up, so 100% accuracy does not reflect real-world performance.
- It does not open links or check them against any database.
- Even if the result is "Safe", never enter a password on an unknown link.
