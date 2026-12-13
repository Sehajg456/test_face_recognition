from flask import Flask, render_template, request, Response
import sqlite3
import csv
import io
import os
from datetime import datetime

# ==========================================
# test_face_recognition — Companion Website
# Connects directly to attendance.db
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "attendance.db")


def get_db():
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@app.route("/")
def index():
    selected_date = request.args.get("date", datetime.now().strftime("%Y-%m-%d"))
    search_query = request.args.get("q", "").strip()

    if not os.path.exists(DB_FILE):
        return render_template(
            "index.html",
            db_missing=True,
            selected_date=selected_date,
            search_query=search_query,
            total=0,
            present=0,
            absent=0,
            records=[],
            absent_students=[],
            all_students=[]
        )

    conn = get_db()
    cursor = conn.cursor()

    # Daily stats
    cursor.execute("SELECT COUNT(*) FROM students")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(DISTINCT student_id)
        FROM attendance
        WHERE date = ? AND status = 'Present'
    """, (selected_date,))
    present = cursor.fetchone()[0]
    absent = max(total - present, 0)

    # Attendance logs for selected date (with optional search)
    like_q = f"%{search_query}%"
    cursor.execute("""
        SELECT a.id, s.name, s.roll_number, s.class_name, a.date, a.time, a.status
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        WHERE a.date = ?
          AND (s.name LIKE ? OR s.roll_number LIKE ? OR s.class_name LIKE ?)
        ORDER BY a.time DESC
    """, (selected_date, like_q, like_q, like_q))
    records = cursor.fetchall()

    # Absent students for selected date
    cursor.execute("""
        SELECT s.name, s.roll_number, s.class_name
        FROM students s
        WHERE NOT EXISTS (
            SELECT 1 FROM attendance a
            WHERE a.student_id = s.id AND a.date = ? AND a.status = 'Present'
        )
        ORDER BY s.roll_number
    """, (selected_date,))
    absent_students = cursor.fetchall()

    # All registered students
    cursor.execute("""
        SELECT id, name, roll_number, class_name
        FROM students
        ORDER BY roll_number
    """)
    all_students = cursor.fetchall()

    conn.close()

    return render_template(
        "index.html",
        db_missing=False,
        selected_date=selected_date,
        search_query=search_query,
        total=total,
        present=present,
        absent=absent,
        records=records,
        absent_students=absent_students,
        all_students=all_students
    )


@app.route("/export")
def export_csv():
    selected_date = request.args.get("date", "")
    conn = get_db()
    cursor = conn.cursor()

    if selected_date:
        cursor.execute("""
            SELECT s.name, s.roll_number, s.class_name, a.date, a.time, a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.id
            WHERE a.date = ?
            ORDER BY a.time DESC
        """, (selected_date,))
        filename = f"attendance_{selected_date}.csv"
    else:
        cursor.execute("""
            SELECT s.name, s.roll_number, s.class_name, a.date, a.time, a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.id
            ORDER BY a.date DESC, a.time DESC
        """)
        filename = "attendance_all.csv"

    rows = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Name", "Roll Number", "Class", "Date", "Time", "Status"])
    for r in rows:
        writer.writerow([r["name"], r["roll_number"], r["class_name"], r["date"], r["time"], r["status"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    print("Starting test_face_recognition Website at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
