
# Multithreaded Linear Regression Server (C)

This project is a **Multiple Linear Regression** server developed using the C programming language, featuring socket programming and a multithreaded architecture. Data preprocessing, matrix operations, and model training processes are implemented entirely in C without reliance on external libraries (beyond standard headers).

## 🚀 Features

* **Socket Programming:** Client-server architecture allowing interaction via `telnet`.
* **Multithreading (Pthreads):** Parallel processing for high performance during data preprocessing and matrix multiplication.
* **Data Preprocessing:** * Min-Max Normalization for numeric features.
* Ordinal and Binary Encoding for categorical data.


* **Matrix Operations:** Matrix inversion via Gauss-Jordan elimination and parallelized matrix multiplication.
* **Ridge Regularization:** Implementation of the  (lambda) parameter to prevent overfitting and address matrix singularity issues.
* **Dynamic Dataset Support:** Ability to load different datasets such as `Housing.csv` and `Student_Performance.csv` at runtime.

## 🛠️ Installation and Execution

### Requirements

* GCC Compiler
* Linux/Unix or Windows (Git Bash/WSL) environment
* `pthread` and `m` (math) libraries

### Compilation

Open your terminal and run the following command in the project directory:

```bash
gcc main.c -o regression_server -lpthread -lm

```

### Running the Server

Start the server:

```bash
./regression_server

```

### Connecting

Connect to the server from a separate terminal using `telnet` (default port 60000):

```bash
telnet localhost 60000

```

## 📊 Usage Workflow

1. Once connected, enter the name of the `.csv` file you wish to load.
2. The server processes the data in parallel and calculates the regression coefficients ().
3. After training is complete, provide input values to receive real-time predictions.

## 📂 Project Structure

* `main.c`: The core file containing server logic, socket management, and mathematical implementations.
* `datasets/`: Sample CSV files used for training.

---

**Note:** This project was developed as part of Computer Engineering academic studies.

---

**Tip:** You can upload this file to GitHub using these commands:

```bash
git add README.md
git commit -m "Add professional README"
git push origin main

```

Would you like me to help you draft a **License** file (e.g., MIT License) to accompany your project?
