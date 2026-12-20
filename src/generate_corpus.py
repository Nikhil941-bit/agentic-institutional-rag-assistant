import os
import pandas as pd


def create_institutional_corpus():
    os.makedirs("data", exist_ok=True)

    documents = [
        {
            "doc_id": "BEU-ACAD-2026-01",
            "title": "Mandatory 75 Percent Attendance Eligibility Rule for End-Semester Examinations",
            "category": "Academics & Attendance",
            "date": "2026-07-15",
            "content": (
                "Under Bihar Engineering University (BEU) academic regulations applicable to all Government "
                "Engineering Colleges in Bihar, a student must maintain a minimum of 75 percent attendance "
                "in theory lectures and laboratory practicals separately in each registered course to be "
                "eligible to appear in the End-Semester Examination. Medical condonation up to 10 percent "
                "(bringing minimum attendance to 65 percent) may be granted only by the Principal upon "
                "submission of verified government hospital medical certificates prior to admit card generation. "
                "Students falling below 65 percent attendance are detained and must re-register for the course."
            ),
        },
        {
            "doc_id": "BEU-ACAD-2026-02",
            "title": "B.Tech Credit System, SGPA and CGPA Grading Regulations",
            "category": "Academics & Attendance",
            "date": "2026-08-02",
            "content": (
                "The 4-year B.Tech program under Bihar Engineering University follows a 160-credit Choice Based "
                "Credit System (CBCS) across eight semesters. Letter grades range from O (10 grade points), "
                "A+ (9 points), A (8 points), B+ (7 points), B (6 points), C (5 points), P (4 points), to F (0 points). "
                "Semester Grade Point Average (SGPA) is computed as the weighted average of grade points earned "
                "multiplied by course credits. Minimum passing marks require 35 percent in end-semester theory "
                "and 40 percent aggregate including Continuous Internal Assessment (CIA)."
            ),
        },
        {
            "doc_id": "BEU-ACAD-2026-03",
            "title": "Mandatory Summer Industrial Internship & Project Evaluation Guidelines",
            "category": "Academics & Attendance",
            "date": "2026-09-10",
            "content": (
                "All B.Tech 7th-semester students must complete a minimum 4-week industrial internship or "
                "institutional training registered through the DSTTE Bihar Internship Portal. Students must submit "
                "a bound internship report along with the completion certificate issued by the host organization. "
                "Evaluation carries 100 marks comprising 40 marks for internal mentor assessment, 30 marks for "
                "technical report documentation, and 30 marks for final viva-voce presentation before the departmental committee."
            ),
        },
        {
            "doc_id": "BEU-ACAD-2026-04",
            "title": "Academic Calendar & Mid-Semester CIA Schedule for Odd Semester 2026",
            "category": "Academics & Attendance",
            "date": "2026-07-28",
            "content": (
                "Classes for B.Tech 3rd, 5th, and 7th semesters commence on August 1, 2026. Continuous Internal "
                "Assessment (CIA) consists of two class tests worth 10 marks each, teacher assessment/assignments "
                "worth 5 marks, and attendance worth 5 marks, totaling 30 internal marks per theory subject. "
                "Mid-semester internal examinations are scheduled during the third week of September 2026."
            ),
        },
        {
            "doc_id": "BEU-EXAM-2026-01",
            "title": "End-Semester Examination Form Fill-Up & Fee Structure Circular",
            "category": "BEU Examinations",
            "date": "2026-10-18",
            "content": (
                "Online examination form fill-up for B.Tech End-Semester Examinations is conducted through the "
                "Bihar Engineering University examination portal. Regular examination fee is Rs. 3,700 per semester "
                "for General and BC/EBC candidates, and Rs. 700 for SC/ST candidates. A late fine of Rs. 500 per day "
                "applies after the regular deadline. Admit cards are downloadable online only after fee payment "
                "verification and Principal approval on the college nodal portal."
            ),
        },
        {
            "doc_id": "BEU-EXAM-2026-02",
            "title": "Carry-Over / Backlog Paper Registration & Year-Back Promotion Rules",
            "category": "BEU Examinations",
            "date": "2026-09-22",
            "content": (
                "A student failing in one or more courses in an odd or even semester is permitted to appear in "
                "carry-over backlog examinations during the corresponding subsequent semester. To be promoted from "
                "first year to second year, a student must earn at least 50 percent of first-year credits and must "
                "not carry more than four backlog papers. Backlog registration fee is Rs. 1,000 for one paper and "
                "Rs. 2,500 for two or more papers."
            ),
        },
        {
            "doc_id": "BEU-EXAM-2026-03",
            "title": "Answer Script Scrutiny, Re-Evaluation & Duplicate Marksheet Procedure",
            "category": "BEU Examinations",
            "date": "2026-11-05",
            "content": (
                "Students dissatisfied with end-semester theory marks may apply online for answer script scrutiny "
                "within 15 days of result publication by paying Rs. 500 per subject via SBI Collect. Scrutiny covers "
                "re-totaling of marks and checking for unevaluated answers. For a duplicate marksheet or provisional "
                "certificate, applicants must submit an affidavit, college forwarding letter, and Rs. 500 challan "
                "to the BEU Controller of Examinations office in Patna."
            ),
        },
        {
            "doc_id": "BEU-EXAM-2026-04",
            "title": "Examination Hall Code of Conduct & Unfair Means (UFM) Penalties",
            "category": "BEU Examinations",
            "date": "2026-11-12",
            "content": (
                "Candidates must report to the examination center 30 minutes before exam commencement with their "
                "printed BEU Admit Card and valid college photo identity card. Programmable calculators, smartwatches, "
                "and mobile phones are strictly prohibited inside the examination hall. Possession of unauthorized "
                "written material attracts Unfair Means (UFM) action resulting in cancellation of the entire semester."
            ),
        },
        {
            "doc_id": "DSTTE-ADM-2026-01",
            "title": "UGEAC B.Tech First-Year Admission Document Verification Checklist",
            "category": "Admissions & Counseling",
            "date": "2026-07-05",
            "content": (
                "Candidates allotted seats in Government Engineering Colleges through BCECEB UGEAC counseling must "
                "report physically with original documents and two self-attested sets: JEE Main Score Card, UGEAC "
                "Rank Card and Provisional Allotment Letter, Class 10th and 12th Marksheets and Passing Certificates, "
                "Bihar Residential/Domicile Certificate, Caste/EWS Certificate, Character Certificate, and Medical Fitness Certificate."
            ),
        },
        {
            "doc_id": "DSTTE-ADM-2026-02",
            "title": "Lateral Entry (BCECE LE) Second-Year Direct Admission Guidelines",
            "category": "Admissions & Counseling",
            "date": "2026-08-10",
            "content": (
                "Diploma holders and B.Sc. graduates admitted directly into B.Tech 3rd semester through BCECE Lateral "
                "Entry (LE) counseling are allotted 10 percent supernumerary seats per branch. Lateral entry students "
                "must complete mandatory bridge courses in Engineering Mathematics and Engineering Mechanics alongside "
                "regular 3rd-semester subjects without additional tuition fees."
            ),
        },
        {
            "doc_id": "DSTTE-ADM-2026-03",
            "title": "Annual Tuition Fee, Development Fee & Caution Money Structure",
            "category": "Admissions & Counseling",
            "date": "2026-07-10",
            "content": (
                "In Bihar Government Engineering Colleges, annual tuition fee is waived (Rs. 120 nominal registration) "
                "for regular state-quota students. Mandatory annual institutional charges include Rs. 2,500 Student "
                "Activity and Development Fee, Rs. 500 Library Fee, Rs. 500 Magazine and Insurance Fee, and a one-time "
                "refundable Institutional Caution Money deposit of Rs. 2,000 collected during first-year admission."
            ),
        },
        {
            "doc_id": "DSTTE-SCH-2026-01",
            "title": "SOP for Issuance of Bonafide & Fee Structure Certificate under Bihar Student Credit Card (BSCC)",
            "category": "Scholarships & Financial Aid",
            "date": "2026-08-18",
            "content": (
                "Students applying for education loans up to Rs. 4 Lakhs under the Mukhyamantri Nishchay Swayam Sahayata "
                "Bhatta Yojana / Bihar Student Credit Card (BSCC) scheme must submit their DRCC acknowledgment receipt, "
                "previous semester marksheet, and library no-dues slip to the College Scholarship Cell. Official Bonafide "
                "and standardized 4-year Fee Structure Certificates are issued digitally within 5 working days."
            ),
        },
        {
            "doc_id": "DSTTE-SCH-2026-02",
            "title": "Bihar Post-Matric Scholarship (PMS) Portal Renewal & Verification Rules",
            "category": "Scholarships & Financial Aid",
            "date": "2026-09-04",
            "content": (
                "SC, ST, BC, and EBC students with annual family income below Rs. 3.0 Lakhs are eligible for the Bihar "
                "Post-Matric Scholarship (PMS) via pmsonline.bih.nic.in. Applicants must upload valid income, caste, "
                "and domicile certificates issued by the Circle Officer/RO along with college-verified bonafide certificate "
                "and previous year pass marksheet. Physical printout must be submitted to the college nodal officer."
            ),
        },
        {
            "doc_id": "DSTTE-SCH-2026-03",
            "title": "AICTE Pragati & Saksham Scholarship Verification Protocol",
            "category": "Scholarships & Financial Aid",
            "date": "2026-10-01",
            "content": (
                "Girl students admitted to AICTE-approved B.Tech courses under Pragati Scholarship (Rs. 50,000 per annum) "
                "and differently-abled students with minimum 40 percent disability under Saksham Scholarship must apply "
                "through the National Scholarship Portal (NSP). Institute-level biometric authentication and document "
                "verification are conducted by the college NSP Nodal Officer before November 30 each academic year."
            ),
        },
        {
            "doc_id": "GEC-HOSTEL-2026-01",
            "title": "Boys & Girls Hostel Allotment Priority, Mess Charges & Discipline Policy",
            "category": "Hostel & Campus Rules",
            "date": "2026-07-20",
            "content": (
                "On-campus hostel rooms are allotted based on distance of permanent residence from the college and "
                "merit rank. Annual hostel maintenance and electricity charge is Rs. 6,000 per year payable via online "
                "challan, while monthly mess charges of approximately Rs. 3,200 are managed by the student mess committee. "
                "Hostel curfew is 8:30 PM for girls and 9:30 PM for boys; biometric attendance is recorded every night."
            ),
        },
        {
            "doc_id": "GEC-HOSTEL-2026-02",
            "title": "Zero-Tolerance Anti-Ragging Policy & Internal Complaints Committee",
            "category": "Hostel & Campus Rules",
            "date": "2026-07-25",
            "content": (
                "In accordance with UGC and AICTE anti-ragging regulations, ragging in any physical, verbal, or digital "
                "form is strictly prohibited inside the campus and hostels. Every student and parent must submit an "
                "online Anti-Ragging Undertaking reference number during annual registration. Proven involvement leads "
                "to immediate suspension, FIR registration, and permanent expulsion from the institution."
            ),
        },
        {
            "doc_id": "GEC-LIB-2026-01",
            "title": "Central Library Book Bank Borrowing Limits & Digital E-Journal Access",
            "category": "Hostel & Campus Rules",
            "date": "2026-08-12",
            "content": (
                "The Central Library operates from 9:00 AM to 6:00 PM on all working days. Undergraduate B.Tech students "
                "may borrow up to 4 textbooks for 15 days using their smart library card, plus 3 additional semester-long "
                "books under the Book Bank scheme for SC/ST and meritorious students. Overdue books incur a fine of Rs. 2 "
                "per day. Remote access to IEEE, Springer, and DELNET e-journals is available via institutional email."
            ),
        },
        {
            "doc_id": "GEC-ADMIN-2026-01",
            "title": "Transfer Certificate (TC), Migration & No-Dues Clearance Workflow",
            "category": "Hostel & Campus Rules",
            "date": "2026-11-20",
            "content": (
                "Graduating students or withdrawing candidates requesting a College Leaving Certificate (CLC/TC) and "
                "Character Certificate must obtain No-Dues signatures from their Parent Department, Central Library, "
                "Hostel Warden, Accounts Section, and Sports Cell. Caution money refund is credited directly to the "
                "student's Aadhaar-seeded bank account within 21 working days of No-Dues approval."
            ),
        },
    ]

    df_docs = pd.DataFrame(documents)
    df_docs.to_csv("data/institutional_notices.csv", index=False)
    print(f"Saved {len(df_docs)} institutional documents to data/institutional_notices.csv")


if __name__ == "__main__":
    create_institutional_corpus()
