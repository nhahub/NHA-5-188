CREATE TABLE IF NOT EXISTS medical_staff(id TEXT PRIMARY KEY, contact_id INTEGER REFERENCES carecontact(id) ON DELETE SET NULL);
CREATE TABLE IF NOT EXISTS medical_profile(resident INTEGER PRIMARY KEY REFERENCES elderlyprofile(id), history TEXT DEFAULT '', notes TEXT DEFAULT '', doctor TEXT DEFAULT '', emergency TEXT DEFAULT '', revision INTEGER DEFAULT 0);
INSERT OR IGNORE INTO medical_profile(resident) SELECT id FROM elderlyprofile;
CREATE TRIGGER IF NOT EXISTS medical_new_resident AFTER INSERT ON elderlyprofile BEGIN
 INSERT INTO medical_profile(resident) VALUES(NEW.id);
END;
CREATE TABLE IF NOT EXISTS medical_condition(id INTEGER PRIMARY KEY,resident INTEGER REFERENCES medical_profile(resident),description TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS medical_injury(id INTEGER PRIMARY KEY,resident INTEGER REFERENCES medical_profile(resident),description TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS medical_allergy(id INTEGER PRIMARY KEY,resident INTEGER REFERENCES medical_profile(resident),description TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS medical_update(id INTEGER PRIMARY KEY,resident INTEGER REFERENCES medical_profile(resident),actor TEXT REFERENCES medical_staff(id),action TEXT,at TEXT);
CREATE TABLE IF NOT EXISTS medication(id INTEGER PRIMARY KEY,resident INTEGER REFERENCES medical_profile(resident),name TEXT,dosage TEXT,instructions TEXT,frequency TEXT,start TEXT,end TEXT,prescriber TEXT,notes TEXT,next_day TEXT,actor TEXT REFERENCES medical_staff(id));
CREATE TABLE IF NOT EXISTS medication_schedule(id INTEGER PRIMARY KEY,medication INTEGER REFERENCES medication(id),time TEXT,UNIQUE(medication,time));
CREATE TABLE IF NOT EXISTS medication_dose(id INTEGER PRIMARY KEY,schedule INTEGER REFERENCES medication_schedule(id),at TEXT,UNIQUE(schedule,at));
CREATE INDEX IF NOT EXISTS medical_dose_at ON medication_dose(at);
CREATE TABLE IF NOT EXISTS medication_administration(dose INTEGER PRIMARY KEY REFERENCES medication_dose(id),status TEXT CHECK(status IN ('Given','Missed','Skipped')),at TEXT,actor TEXT REFERENCES medical_staff(id));
