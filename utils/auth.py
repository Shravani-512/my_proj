import csv

DOCTORS_FILE = "data/doctors.csv"

def register_doctor(username, email, password):
    with open(DOCTORS_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([username, email, password])

def login_doctor(email, password):
    with open(DOCTORS_FILE, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[1] == email and row[2] == password:
                return row[0]
    return None
