import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import sqlite3
import cv2
import numpy as np
import csv
import os
import shutil
from datetime import datetime
from collections import deque, Counter

# ==========================================
# test_face_recognition — AI ATTENDANCE SYSTEM V3
# Python 3.13 | Tkinter | OpenCV | SQLite
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "attendance.db")
FACE_DIR = os.path.join(BASE_DIR, "face_data")
MODEL_FILE = os.path.join(BASE_DIR, "face_model.yml")

# LBPH distance: lower means a closer match.
CONFIDENCE_LIMIT = 60
VOTE_WINDOW = 8
MIN_MATCH_VOTES = 5

os.makedirs(FACE_DIR, exist_ok=True)


# ==========================================
# DATABASE
# ==========================================

def connect_db():
    connection = sqlite3.connect(DB_FILE, timeout=10)
    connection.execute("PRAGMA busy_timeout = 10000")
    return connection


def create_database():
    connection = connect_db()
    connection.execute("PRAGMA journal_mode = WAL")
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            class_name TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            date TEXT,
            time TEXT,
            status TEXT DEFAULT 'Present'
        )
    """)

    cursor.execute("PRAGMA table_info(attendance)")
    columns = [row[1] for row in cursor.fetchall()]

    if "date" not in columns:
        cursor.execute("ALTER TABLE attendance ADD COLUMN date TEXT")
    if "time" not in columns:
        cursor.execute("ALTER TABLE attendance ADD COLUMN time TEXT")
    if "status" not in columns:
        cursor.execute(
            "ALTER TABLE attendance ADD COLUMN status TEXT DEFAULT 'Present'"
        )

    cursor.execute("PRAGMA table_info(attendance)")
    columns = [row[1] for row in cursor.fetchall()]

    if "attendance_date" in columns:
        cursor.execute("""
            UPDATE attendance
            SET date = attendance_date
            WHERE date IS NULL OR date = ''
        """)
    if "attendance_time" in columns:
        cursor.execute("""
            UPDATE attendance
            SET time = attendance_time
            WHERE time IS NULL OR time = ''
        """)

    connection.commit()
    connection.close()


# ==========================================
# REGISTER STUDENT
# ==========================================

def register_student():
    name = name_entry.get().strip()
    roll = roll_entry.get().strip()
    class_name = class_entry.get().strip()

    if not name or not roll or not class_name:
        messagebox.showwarning("Missing Information", "Please fill in all fields.")
        return

    connection = connect_db()
    cursor = connection.cursor()

    try:
        cursor.execute("""
            INSERT INTO students (name, roll_number, class_name)
            VALUES (?, ?, ?)
        """, (name, roll, class_name))
        connection.commit()

        messagebox.showinfo("Success", "Student registered successfully!")
        name_entry.delete(0, tk.END)
        roll_entry.delete(0, tk.END)
        class_entry.delete(0, tk.END)
        refresh_student_dropdown()
        refresh_dashboard()

    except sqlite3.IntegrityError:
        messagebox.showerror("Duplicate Roll Number", "This roll number already exists.")

    finally:
        connection.close()


# ==========================================
# STUDENT DROPDOWN
# ==========================================

def refresh_student_dropdown():
    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, name, roll_number
        FROM students
        ORDER BY roll_number
    """)
    records = cursor.fetchall()
    connection.close()

    options = [f"{sid} | {name} | {roll}" for sid, name, roll in records]
    student_dropdown["values"] = options

    if options:
        student_dropdown.current(0)
    else:
        student_dropdown.set("")


# ==========================================
# VIEW STUDENTS
# ==========================================

def view_students():
    window = tk.Toplevel(root)
    window.title("Registered Students")
    window.geometry("650x400")

    table = ttk.Treeview(
        window, columns=("ID", "Name", "Roll", "Class"), show="headings"
    )
    col_widths = {"ID": 60, "Name": 220, "Roll": 140, "Class": 180}
    for column in ("ID", "Name", "Roll", "Class"):
        table.heading(column, text=column)
        table.column(column, width=col_widths[column], anchor="center")
    table.pack(fill="both", expand=True, padx=10, pady=10)

    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, name, roll_number, class_name
        FROM students
        ORDER BY roll_number
    """)
    records = cursor.fetchall()
    connection.close()

    for record in records:
        table.insert("", "end", values=record)

    if not records:
        messagebox.showinfo("No Students", "No students registered yet.", parent=window)


# ==========================================
# FACE IMAGE PREPROCESSING
# ==========================================

def preprocess_face(gray_face):
    """Normalize contrast and resize face images consistently."""
    face = cv2.resize(gray_face, (200, 200))
    face = cv2.equalizeHist(face)
    return face


# ==========================================
# FACE REGISTRATION
# ==========================================

def register_face():
    selected = student_dropdown.get()

    if not selected:
        messagebox.showwarning("No Student", "Select a student first.")
        return

    student_id = int(selected.split("|")[0].strip())
    student_name = selected.split("|")[1].strip()

    consent = messagebox.askyesno(
        "Face Enrollment Consent",
        f"Enroll {student_name}'s face for test_face_recognition?\n\n"
        "Proceed only if this person has explicitly agreed."
    )
    if not consent:
        return

    student_folder = os.path.join(FACE_DIR, str(student_id))
    os.makedirs(student_folder, exist_ok=True)

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        messagebox.showerror("Camera Error", "Unable to access webcam.")
        return

    count = 0
    messagebox.showinfo(
        "Face Registration",
        "Look at the webcam naturally.\n"
        "Try slight changes in angle and expression.\n"
        "Press Q to stop."
    )

    try:
        while count < 30:
            success, frame = camera.read()
            if not success:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )

            if len(faces) == 1:
                x, y, w, h = faces[0]
                face = preprocess_face(gray[y:y+h, x:x+w])

                file_path = os.path.join(student_folder, f"{count}.jpg")
                cv2.imwrite(file_path, face)
                count += 1

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(
                frame, f"Samples: {count}/30", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            cv2.imshow("Face Registration", frame)

            if cv2.waitKey(250) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    if count >= 10:
        messagebox.showinfo(
            "Registration Complete",
            f"Captured {count} face samples for {student_name}.\n"
            "Next, train the face model."
        )
    else:
        messagebox.showwarning(
            "Incomplete", "Not enough samples captured. Please try again."
        )


# ==========================================
# TRAIN FACE MODEL
# ==========================================

def train_face_model():
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        messagebox.showerror(
            "OpenCV Module Missing",
            "The cv2.face module is unavailable.\n"
            "Install opencv-contrib-python in your Python environment."
        )
        return False

    faces = []
    labels = []

    for student_folder in os.listdir(FACE_DIR):
        folder_path = os.path.join(FACE_DIR, student_folder)
        if not os.path.isdir(folder_path):
            continue

        try:
            student_id = int(student_folder)
        except ValueError:
            continue

        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            faces.append(preprocess_face(image))
            labels.append(student_id)

    if len(faces) < 10:
        messagebox.showwarning("Insufficient Data", "Register face samples first.")
        return False

    recognizer.train(faces, np.array(labels, dtype=np.int32))
    recognizer.save(MODEL_FILE)

    messagebox.showinfo(
        "Training Complete", f"Model trained with {len(faces)} face samples."
    )
    return True


# ==========================================
# ATTENDANCE MARKING
# ==========================================

def save_attendance(student_id):
    connection = connect_db()
    result = "Already Marked"

    try:
        cursor = connection.cursor()
        current_date = datetime.now().strftime("%Y-%m-%d")
        current_time = datetime.now().strftime("%H:%M:%S")

        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute("PRAGMA table_info(attendance)")
        column_info = cursor.fetchall()
        columns = [row[1] for row in column_info]

        date_columns = [
            name for name in ("date", "attendance_date") if name in columns
        ]

        if date_columns:
            conditions = " OR ".join(f"{name} = ?" for name in date_columns)
            params = [student_id] + [current_date] * len(date_columns)
            cursor.execute(
                f"SELECT id FROM attendance "
                f"WHERE student_id = ? AND ({conditions}) LIMIT 1",
                params
            )
        else:
            cursor.execute(
                "SELECT id FROM attendance WHERE student_id = ? LIMIT 1",
                (student_id,)
            )

        if cursor.fetchone():
            result = "Already Marked"
        else:
            values = {
                "student_id": student_id,
                "date": current_date,
                "attendance_date": current_date,
                "time": current_time,
                "attendance_time": current_time,
                "status": "Present"
            }

            insert_columns = []
            insert_values = []

            for column in column_info:
                column_name = column[1]
                not_null = bool(column[3])
                default_value = column[4]
                primary_key = bool(column[5])

                if primary_key:
                    continue

                if column_name in values:
                    insert_columns.append(column_name)
                    insert_values.append(values[column_name])
                elif not_null and default_value is None:
                    raise sqlite3.IntegrityError(
                        f"Database has an unhandled required column: {column_name}"
                    )

            names_sql = ", ".join(insert_columns)
            placeholders = ", ".join("?" for _ in insert_values)

            cursor.execute(
                f"INSERT INTO attendance ({names_sql}) VALUES ({placeholders})",
                insert_values
            )
            connection.commit()
            result = "Marked"

    except sqlite3.OperationalError as error:
        try:
            connection.rollback()
        except sqlite3.Error:
            pass

        if "locked" in str(error).lower() or "busy" in str(error).lower():
            result = "DB Busy - retry"
        else:
            raise

    finally:
        connection.close()

    return result


# ==========================================
# FACE RECOGNITION
# ==========================================

def recognize_face():
    if not os.path.exists(MODEL_FILE):
        messagebox.showwarning("Model Missing", "Please train the face model first.")
        return

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_FILE)
    except Exception as error:
        messagebox.showerror("Model Error", str(error))
        return

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        messagebox.showerror("Camera Error", "Unable to access webcam.")
        return

    prediction_history = deque(maxlen=VOTE_WINDOW)
    marked_this_session = set()
    failed_reads = 0
    reconnect_attempts = 0
    max_reconnect_attempts = 5
    last_frame = None

    messagebox.showinfo(
        "Face Recognition",
        "Recognition started.\n"
        "The preview will stay open during temporary camera read problems.\n"
        "Press Q in the webcam window to stop."
    )

    try:
        while True:
            success, frame = camera.read()

            if not success or frame is None:
                failed_reads += 1
                status_message = (
                    f"Camera read failed ({failed_reads}). Trying to reconnect..."
                )

                if last_frame is not None:
                    preview = last_frame.copy()
                    cv2.putText(
                        preview, status_message, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
                    )
                    cv2.imshow("test_face_recognition — Live Camera", preview)
                    if cv2.waitKey(30) & 0xFF == ord("q"):
                        break
                else:
                    preview = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        preview, status_message, (20, 230),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
                    )
                    cv2.imshow("test_face_recognition — Live Camera", preview)
                    if cv2.waitKey(30) & 0xFF == ord("q"):
                        break

                if failed_reads >= 10:
                    camera.release()
                    cv2.waitKey(100)
                    camera = cv2.VideoCapture(0)
                    failed_reads = 0
                    reconnect_attempts += 1

                    if reconnect_attempts >= max_reconnect_attempts:
                        status_message = (
                            "Repeated camera failures. Press Q to close this window."
                        )
                        preview = (
                            last_frame.copy()
                            if last_frame is not None
                            else np.zeros((480, 640, 3), dtype=np.uint8)
                        )
                        cv2.putText(
                            preview, status_message, (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
                        )
                        cv2.imshow("test_face_recognition — Live Camera", preview)

                        while True:
                            if cv2.waitKey(50) & 0xFF == ord("q"):
                                return

                continue

            failed_reads = 0
            last_frame = frame.copy()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )

            if len(faces) == 0:
                prediction_history.clear()

            for (x, y, w, h) in faces:
                face = preprocess_face(gray[y:y+h, x:x+w])
                label, confidence = recognizer.predict(face)

                if confidence <= CONFIDENCE_LIMIT:
                    prediction_history.append(label)
                else:
                    prediction_history.append(-1)

                counts = Counter(prediction_history)
                best_label, votes = counts.most_common(1)[0]

                if best_label != -1 and votes >= MIN_MATCH_VOTES:
                    connection = None
                    try:
                        connection = connect_db()
                        cursor = connection.cursor()
                        cursor.execute(
                            "SELECT name, roll_number FROM students WHERE id = ?",
                            (best_label,)
                        )
                        student = cursor.fetchone()
                    except sqlite3.OperationalError:
                        student = None
                        display_text = "Database busy - retrying"
                        color = (0, 165, 255)
                    finally:
                        if connection is not None:
                            connection.close()

                    if student:
                        name, roll = student

                        if best_label not in marked_this_session:
                            result = save_attendance(best_label)
                            if result in ("Marked", "Already Marked"):
                                marked_this_session.add(best_label)
                        else:
                            result = "Already Marked"

                        if result == "DB Busy - retry":
                            display_text = f"{name} ({roll}) - DB busy, retrying"
                            color = (0, 165, 255)
                        else:
                            display_text = f"{name} ({roll}) - {result}"
                            color = (0, 255, 0)
                    else:
                        display_text = "Unknown Student"
                        color = (0, 0, 255)
                else:
                    if confidence <= CONFIDENCE_LIMIT:
                        display_text = f"Checking... ({votes}/{MIN_MATCH_VOTES})"
                        color = (0, 165, 255)
                    else:
                        display_text = "Unknown Student"
                        color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(
                    frame, display_text, (x, max(y-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

            cv2.imshow("test_face_recognition — Live Camera", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    except Exception as error:
        messagebox.showerror(
            "Recognition Error",
            "The recognition loop encountered an error:\n\n"
            f"{type(error).__name__}: {error}"
        )

    finally:
        camera.release()
        cv2.destroyAllWindows()
        refresh_dashboard()


# ==========================================
# VIEW ATTENDANCE (FIXED COLUMN WIDTHS & DELETE)
# ==========================================

def view_attendance_records():
    window = tk.Toplevel(root)
    window.title("Attendance Records")
    window.geometry("900x480")

    columns = ("ID", "Name", "Roll", "Class", "Date", "Time", "Status")
    table = ttk.Treeview(window, columns=columns, show="headings")

    col_widths = {
        "ID": 55,
        "Name": 180,
        "Roll": 110,
        "Class": 130,
        "Date": 115,
        "Time": 110,
        "Status": 110
    }

    for column in columns:
        table.heading(column, text=column)
        table.column(column, width=col_widths[column], minwidth=50, anchor="center", stretch=True)

    table.pack(fill="both", expand=True, padx=10, pady=(10, 5))

    def load_records():
        for item in table.get_children():
            table.delete(item)
        connection = connect_db()
        cursor = connection.cursor()
        cursor.execute("""
            SELECT attendance.id, students.name, students.roll_number,
                   students.class_name, attendance.date, attendance.time,
                   attendance.status
            FROM attendance
            JOIN students ON attendance.student_id = students.id
            ORDER BY attendance.date DESC, attendance.time DESC
        """)
        records = cursor.fetchall()
        connection.close()

        for record in records:
            table.insert("", "end", values=record)
        return records

    def delete_selected_record():
        selected = table.selection()
        if not selected:
            messagebox.showwarning("Select Record", "Select an attendance row to delete.", parent=window)
            return
        values = table.item(selected[0], "values")
        att_id, name, date_val = values[0], values[1], values[4]
        if messagebox.askyesno("Confirm Delete", f"Delete attendance record #{att_id} ({name} on {date_val})?", parent=window):
            connection = connect_db()
            cursor = connection.cursor()
            cursor.execute("DELETE FROM attendance WHERE id = ?", (att_id,))
            connection.commit()
            connection.close()
            load_records()
            refresh_dashboard()

    tk.Button(
        window, text="Delete Selected Record",
        bg="#dc2626", fg="white", command=delete_selected_record
    ).pack(pady=(5, 10))

    records = load_records()
    if not records:
        messagebox.showinfo("No Records", "No attendance records found.", parent=window)


# ==========================================
# EXPORT CSV
# ==========================================

def export_attendance():
    file_path = filedialog.asksaveasfilename(
        title="Save Attendance Report",
        defaultextension=".csv",
        filetypes=[("CSV Files", "*.csv")]
    )
    if not file_path:
        return

    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT students.name, students.roll_number, students.class_name,
               attendance.date, attendance.time, attendance.status
        FROM attendance
        JOIN students ON attendance.student_id = students.id
        ORDER BY attendance.date DESC, attendance.time DESC
    """)
    records = cursor.fetchall()
    connection.close()

    try:
        with open(file_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Name", "Roll Number", "Class", "Date", "Time", "Status"])
            writer.writerows(records)

        messagebox.showinfo("Export Successful", "CSV report saved successfully!")

    except Exception as error:
        messagebox.showerror("Export Error", str(error))


# ==========================================
# DASHBOARD + ABSENT + DATE REPORT + SEARCH
# ==========================================

def get_daily_summary(selected_date=None):
    if selected_date is None:
        selected_date = datetime.now().strftime("%Y-%m-%d")
    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("SELECT COUNT(*) FROM students")
    total = cursor.fetchone()[0]
    cursor.execute("""
        SELECT COUNT(DISTINCT student_id) FROM attendance
        WHERE date = ? AND status = 'Present'
    """, (selected_date,))
    present = cursor.fetchone()[0]
    connection.close()
    return total, present, max(total - present, 0)


def refresh_dashboard():
    today = datetime.now().strftime("%Y-%m-%d")
    total, present, absent = get_daily_summary(today)
    total_value.config(text=str(total))
    present_value.config(text=str(present))
    absent_value.config(text=str(absent))
    date_value.config(text=today)


def view_absent_students():
    today = datetime.now().strftime("%Y-%m-%d")
    window = tk.Toplevel(root)
    window.title("Absent Students - " + today)
    window.geometry("650x420")
    columns = ("Name", "Roll Number", "Class")
    table = ttk.Treeview(window, columns=columns, show="headings")
    for col in columns:
        table.heading(col, text=col)
        table.column(col, width=180, anchor="center")
    table.pack(fill="both", expand=True, padx=12, pady=12)
    connection = connect_db()
    cursor = connection.cursor()
    cursor.execute("""
        SELECT s.name, s.roll_number, s.class_name
        FROM students s
        WHERE NOT EXISTS (
            SELECT 1 FROM attendance a
            WHERE a.student_id = s.id AND a.date = ? AND a.status = 'Present'
        )
        ORDER BY s.roll_number
    """, (today,))
    rows = cursor.fetchall()
    connection.close()
    for row in rows:
        table.insert("", "end", values=row)
    tk.Label(
        window, text=f"Absent / not yet marked today: {len(rows)}",
        font=("Arial", 11, "bold")
    ).pack(pady=(0, 10))


def view_date_report():
    window = tk.Toplevel(root)
    window.title("Date-wise Attendance Report")
    window.geometry("850x480")
    top = tk.Frame(window)
    top.pack(fill="x", padx=12, pady=10)
    tk.Label(top, text="Date (YYYY-MM-DD):").pack(side="left")
    date_entry = tk.Entry(top, width=15)
    date_entry.insert(0, datetime.now().strftime("%Y-%m-%d"))
    date_entry.pack(side="left", padx=8)
    summary = tk.Label(top, text="", font=("Arial", 10, "bold"))
    summary.pack(side="left", padx=12)
    columns = ("Name", "Roll", "Class", "Date", "Time", "Status")
    table = ttk.Treeview(window, columns=columns, show="headings")
    for col in columns:
        table.heading(col, text=col)
        table.column(col, width=125, anchor="center")
    table.pack(fill="both", expand=True, padx=12, pady=8)

    def load_report():
        chosen = date_entry.get().strip()
        try:
            datetime.strptime(chosen, "%Y-%m-%d")
        except ValueError:
            messagebox.showerror("Invalid date", "Use YYYY-MM-DD format.", parent=window)
            return
        for item in table.get_children():
            table.delete(item)
        connection = connect_db()
        cursor = connection.cursor()
        cursor.execute("""
            SELECT s.name, s.roll_number, s.class_name, a.date, a.time, a.status
            FROM attendance a JOIN students s ON a.student_id = s.id
            WHERE a.date = ? ORDER BY s.roll_number
        """, (chosen,))
        rows = cursor.fetchall()
        connection.close()
        for row in rows:
            table.insert("", "end", values=row)
        total, present, absent = get_daily_summary(chosen)
        summary.config(text=f"Total: {total} | Present: {present} | Not marked: {absent}")

    tk.Button(top, text="Show Report", command=load_report).pack(side="left", padx=5)
    load_report()


def search_students():
    window = tk.Toplevel(root)
    window.title("Search / Delete Students")
    window.geometry("650x420")
    top = tk.Frame(window)
    top.pack(fill="x", padx=12, pady=12)

    tk.Label(top, text="Search (Name / Roll / Class):").pack(side="left")
    query_entry = tk.Entry(top, width=25)
    query_entry.pack(side="left", padx=8)

    columns = ("ID", "Name", "Roll Number", "Class")
    table = ttk.Treeview(window, columns=columns, show="headings")
    for col in columns:
        table.heading(col, text=col)
        table.column(col, width=150, anchor="center")
    table.pack(fill="both", expand=True, padx=12, pady=8)

    def perform_search(*args):
        q = f"%{query_entry.get().strip()}%"
        for item in table.get_children():
            table.delete(item)
        connection = connect_db()
        cursor = connection.cursor()
        cursor.execute("""
            SELECT id, name, roll_number, class_name
            FROM students
            WHERE name LIKE ? OR roll_number LIKE ? OR class_name LIKE ?
            ORDER BY roll_number
        """, (q, q, q))
        for row in cursor.fetchall():
            table.insert("", "end", values=row)
        connection.close()

    def delete_selected():
        selected = table.selection()
        if not selected:
            messagebox.showwarning("Select Student", "Select a student to delete.", parent=window)
            return
        values = table.item(selected[0], "values")
        sid, name = values[0], values[1]
        if messagebox.askyesno("Confirm Delete", f"Delete {name} and all their data?", parent=window):
            connection = connect_db()
            cursor = connection.cursor()
            cursor.execute("DELETE FROM attendance WHERE student_id = ?", (sid,))
            cursor.execute("DELETE FROM students WHERE id = ?", (sid,))
            connection.commit()
            connection.close()

            folder = os.path.join(FACE_DIR, str(sid))
            if os.path.exists(folder):
                shutil.rmtree(folder)

            perform_search()
            refresh_student_dropdown()
            refresh_dashboard()
            messagebox.showinfo(
                "Deleted",
                f"{name} removed. Retrain the model to update recognition.",
                parent=window
            )

    query_entry.bind("<KeyRelease>", perform_search)
    tk.Button(top, text="Search", command=perform_search).pack(side="left", padx=4)
    tk.Button(
        window, text="Delete Selected Student",
        bg="#dc2626", fg="white", command=delete_selected
    ).pack(pady=8)
    perform_search()


# ==========================================
# MAIN GUI INTERFACE
# ==========================================

create_database()

root = tk.Tk()
root.title("test_face_recognition | AI Attendance System")
root.geometry("960x620")
root.configure(bg="#f4f6f9")

# Header
header = tk.Frame(root, bg="#1e293b", pady=15)
header.pack(fill="x")
tk.Label(
    header, text="test_face_recognition — AI Attendance System",
    font=("Arial", 18, "bold"), bg="#1e293b", fg="white"
).pack()

# Dashboard Stats Bar
stats_frame = tk.Frame(root, bg="#f4f6f9", pady=12)
stats_frame.pack(fill="x", padx=20)


def create_stat_card(parent, title, color):
    card = tk.Frame(parent, bg="white", bd=1, relief="solid", padx=20, pady=10)
    card.pack(side="left", expand=True, fill="x", padx=6)
    tk.Label(card, text=title, font=("Arial", 10), bg="white", fg="#64748b").pack()
    val = tk.Label(card, text="0", font=("Arial", 18, "bold"), bg="white", fg=color)
    val.pack()
    return val


date_value = create_stat_card(stats_frame, "Date", "#334155")
total_value = create_stat_card(stats_frame, "Total Students", "#2563eb")
present_value = create_stat_card(stats_frame, "Present Today", "#16a34a")
absent_value = create_stat_card(stats_frame, "Absent / Pending", "#dc2626")

# Main Content Area (2 Columns)
main_area = tk.Frame(root, bg="#f4f6f9")
main_area.pack(fill="both", expand=True, padx=20, pady=10)

# Left Column: Student Registration
left_frame = tk.LabelFrame(
    main_area, text=" 1. Register New Student ",
    font=("Arial", 11, "bold"), bg="white", padx=15, pady=15
)
left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

tk.Label(left_frame, text="Full Name:", bg="white").pack(anchor="w", pady=(5, 0))
name_entry = tk.Entry(left_frame, font=("Arial", 11))
name_entry.pack(fill="x", pady=5)

tk.Label(left_frame, text="Roll Number:", bg="white").pack(anchor="w", pady=(5, 0))
roll_entry = tk.Entry(left_frame, font=("Arial", 11))
roll_entry.pack(fill="x", pady=5)

tk.Label(left_frame, text="Class / Section:", bg="white").pack(anchor="w", pady=(5, 0))
class_entry = tk.Entry(left_frame, font=("Arial", 11))
class_entry.pack(fill="x", pady=5)

tk.Button(
    left_frame, text="Save Student", font=("Arial", 11, "bold"),
    bg="#2563eb", fg="white", pady=6, command=register_student
).pack(fill="x", pady=15)

# Right Column: Face AI & Attendance Actions
right_frame = tk.LabelFrame(
    main_area, text=" 2. Face Enrollment & AI Recognition ",
    font=("Arial", 11, "bold"), bg="white", padx=15, pady=15
)
right_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))

tk.Label(right_frame, text="Select Student for Face Capture:", bg="white").pack(anchor="w", pady=(5, 0))
student_dropdown = ttk.Combobox(right_frame, state="readonly", font=("Arial", 10))
student_dropdown.pack(fill="x", pady=5)

tk.Button(
    right_frame, text="Step A: Capture Face Samples", font=("Arial", 10, "bold"),
    bg="#0284c7", fg="white", pady=5, command=register_face
).pack(fill="x", pady=5)

tk.Button(
    right_frame, text="Step B: Train AI Model", font=("Arial", 10, "bold"),
    bg="#7c3aed", fg="white", pady=5, command=train_face_model
).pack(fill="x", pady=5)

tk.Button(
    right_frame, text="START ATTENDANCE RECOGNITION", font=("Arial", 12, "bold"),
    bg="#16a34a", fg="white", pady=10, command=recognize_face
).pack(fill="x", pady=15)

# Bottom Bar: Reports & Management
bottom_bar = tk.LabelFrame(
    root, text=" Reports & Records ",
    font=("Arial", 10, "bold"), bg="white", padx=10, pady=10
)
bottom_bar.pack(fill="x", padx=20, pady=(0, 15))

btn_specs = [
    ("View Students", view_students),
    ("Search / Delete", search_students),
    ("All Attendance", view_attendance_records),
    ("Absent Today", view_absent_students),
    ("Date Report", view_date_report),
    ("Export CSV", export_attendance),
    ("Refresh Stats", refresh_dashboard),
]

for text, cmd in btn_specs:
    tk.Button(bottom_bar, text=text, command=cmd, padx=8, pady=4).pack(
        side="left", expand=True, fill="x", padx=3
    )

# Initialize Data on Startup
refresh_student_dropdown()
refresh_dashboard()

root.mainloop()
