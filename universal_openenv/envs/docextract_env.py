"""
docextract_env.py — Document Extraction Environment for Universal OpenEnv.

Presents the agent with unstructured/semi-structured documents and requires
extraction of structured fields of increasing complexity. Uses fuzzy string
matching (thefuzz) for field-level grading to handle minor formatting differences.

ENV_NAME: "docextract"
Tasks: easy_docextract_task / medium_docextract_task / hard_docextract_task
"""

from __future__ import annotations

import random
import re
import uuid
from typing import Any, Dict, List, Optional

from thefuzz import fuzz

from universal_openenv.core.base_env import (
    Action,
    BaseEnv,
    ObservationResult,
    StateSnapshot,
    StepResult,
    TaskSpec,
)
from universal_openenv.core.reward import (
    DOCEXTRACT_REWARD_CONFIG,
    clamp,
    compute_reward,
    efficiency_score,
)


# ---------------------------------------------------------------------------
# Document Templates — 15+ across 5 document types
# ---------------------------------------------------------------------------

EASY_DOCUMENTS = [
    {
        "document_type": "invoice",
        "raw_text": """
INVOICE

Invoice Number: INV-2024-0051
Date Issued: March 15, 2024
Due Date: April 14, 2024

Bill To:
  Acme Corporation
  123 Business Ave, New York, NY 10001

From:
  CloudServices Ltd.
  456 Tech Park, San Francisco, CA 94102

Description:
  Annual SaaS Subscription (Pro Plan) — 12 months
  Unit Price: $1,200.00
  Quantity: 1

Subtotal: $1,200.00
Tax (8.5%): $102.00
TOTAL AMOUNT DUE: $1,302.00

Payment Terms: Net 30
Bank: First National Bank | Account: 8821-44902 | Routing: 021000089
""",
        "field_schema": [
            {"name": "invoice_number", "type": "string", "required": True},
            {"name": "total_amount", "type": "string", "required": True},
            {"name": "due_date", "type": "string", "required": True},
        ],
        "extraction_instructions": "Extract only the explicitly labelled fields. For total_amount, use the TOTAL AMOUNT DUE value.",
        "expected_fields": {
            "invoice_number": "INV-2024-0051",
            "total_amount": "$1,302.00",
            "due_date": "April 14, 2024",
        },
    },
    {
        "document_type": "invoice",
        "raw_text": """
TAX INVOICE #TXI-8831

Vendor: Bright Hosting Solutions
Customer: Nexus Digital Inc.
Customer ID: NDI-4420

Issue Date: 01/22/2024
Payment Due: 02/21/2024

Services Rendered:
  - Managed Cloud Hosting (3 servers): $2,400.00/month
  - SSL Certificate Renewal: $199.00
  - 24/7 Support Package: $399.00

Net Amount: $2,998.00
GST (10%): $299.80
INVOICE TOTAL: $3,297.80

Please reference invoice number when making payment.
""",
        "field_schema": [
            {"name": "invoice_number", "type": "string", "required": True},
            {"name": "total_amount", "type": "string", "required": True},
            {"name": "due_date", "type": "string", "required": True},
        ],
        "extraction_instructions": "Invoice number is after the # symbol in the header. Total amount is INVOICE TOTAL.",
        "expected_fields": {
            "invoice_number": "TXI-8831",
            "total_amount": "$3,297.80",
            "due_date": "02/21/2024",
        },
    },
    {
        "document_type": "invoice",
        "raw_text": """
Freelance Invoice

Consultant: Dr. Marcus Webb
Client: TechStack Ventures
Project: API Integration & Documentation

Invoice ID: FRL-2024-009
Billing Date: February 5, 2024
Due Date: March 7, 2024

Itemised Charges:
  Backend API design (40 hrs × $150/hr): $6,000.00
  Technical documentation (15 hrs × $120/hr): $1,800.00
  Code review (5 hrs × $150/hr): $750.00

Total Before Tax: $8,550.00
Tax (0% — self-employed waiver): $0.00
AMOUNT DUE: $8,550.00

Late payment fee: 2% per month after due date.
""",
        "field_schema": [
            {"name": "invoice_number", "type": "string", "required": True},
            {"name": "total_amount", "type": "string", "required": True},
            {"name": "due_date", "type": "string", "required": True},
        ],
        "extraction_instructions": "Invoice number is labeled 'Invoice ID'. Total amount is AMOUNT DUE.",
        "expected_fields": {
            "invoice_number": "FRL-2024-009",
            "total_amount": "$8,550.00",
            "due_date": "March 7, 2024",
        },
    },
    {
        "document_type": "invoice",
        "raw_text": """
------------------------------------
INVOICE FROM: Quantum Analytics Corp
TO: DataDriven Ltd.
------------------------------------
Reference No.: QAC-INV-7710
Invoice Date: 2024-03-01
Due By: 2024-03-31

Consulting Services — Q1 2024 Retainer

Monthly analytics consulting: $5,000.00
Dashboard setup (one-time): $1,500.00
Training session (2 days): $2,000.00

SUBTOTAL: $8,500.00
Discount (10%): -$850.00
NET TOTAL DUE: $7,650.00
------------------------------------
""",
        "field_schema": [
            {"name": "invoice_number", "type": "string", "required": True},
            {"name": "total_amount", "type": "string", "required": True},
            {"name": "due_date", "type": "string", "required": True},
        ],
        "extraction_instructions": "Invoice number is 'Reference No.'. Total is NET TOTAL DUE (after discount).",
        "expected_fields": {
            "invoice_number": "QAC-INV-7710",
            "total_amount": "$7,650.00",
            "due_date": "2024-03-31",
        },
    },
]

MEDIUM_DOCUMENTS = [
    {
        "document_type": "contract",
        "raw_text": """
SOFTWARE LICENSE AGREEMENT

This Software License Agreement ("Agreement") is entered into on December 1, 2023,
by and between:

LICENSOR: Orbital Software Inc., a Delaware corporation, with its principal office at
  1200 Innovation Drive, Austin, TX 78701 ("Licensor")

LICENSEE: Pinnacle Analytics Group, a New York LLC, with offices at
  88 Wall Street, Suite 1400, New York, NY 10005 ("Licensee")

1. LICENSE GRANT
Licensor hereby grants Licensee a non-exclusive, non-transferable license to use
the OrbitDB Enterprise Suite software for internal business operations only.
License type: Enterprise — up to 500 concurrent users.

2. TERM
This Agreement commences on the Effective Date and shall remain in force for a period
of twenty-four (24) months. The activation period begins thirty (30) days after
the signed date.

3. FEES
Annual License Fee: $48,000 USD per year, payable within 30 days of invoice.
Implementation Fee (one-time): $12,500 USD.
Support Tier: Gold — included in base license fee.

4. GOVERNING LAW
This Agreement shall be governed by the laws of the State of Delaware.

5. TERMINATION
Either party may terminate this Agreement with 90 days' written notice.

Signed: December 1, 2023
""",
        "field_schema": [
            {"name": "licensor_name", "type": "string", "required": True},
            {"name": "licensee_name", "type": "string", "required": True},
            {"name": "contract_date", "type": "string", "required": True},
            {"name": "effective_date", "type": "string", "required": True},
            {"name": "annual_fee", "type": "string", "required": True},
            {"name": "governing_law", "type": "string", "required": True},
        ],
        "extraction_instructions": (
            "effective_date is NOT explicitly stated but is derived: signed December 1, 2023 "
            "plus a 30-day activation period = January 1, 2024. "
            "governing_law references the state-level jurisdiction."
        ),
        "expected_fields": {
            "licensor_name": "Orbital Software Inc.",
            "licensee_name": "Pinnacle Analytics Group",
            "contract_date": "December 1, 2023",
            "effective_date": "January 1, 2024",
            "annual_fee": "$48,000",
            "governing_law": "Delaware",
        },
    },
    {
        "document_type": "contract",
        "raw_text": """
SERVICE AGREEMENT

Date: March 10, 2024

Provider: BlueWave Consulting LLC ("Provider")
Client: Sterling Financial Group ("Client")

SCOPE OF SERVICES
Provider agrees to deliver the following services:
  a) Monthly financial reporting and analysis
  b) Quarterly strategy advisory sessions (maximum 8 hours/quarter)
  c) On-demand data modelling support (up to 20 hours/month)

COMPENSATION
Monthly Retainer Fee: $8,500 USD
Overage Rate: $350/hour beyond monthly allocation

PAYMENT
Invoices are issued on the 1st of each month. Payment is due within 15 days.

TERM AND RENEWAL
The initial term of this Agreement is twelve (12) months, commencing thirty (30) days
after execution. If not terminated, the Agreement auto-renews for successive 6-month terms.
The Agreement was executed on March 10, 2024.

CONFIDENTIALITY
All information exchanged under this Agreement is considered confidential for 3 years
after termination.

JURISDICTION
Any disputes shall be resolved under the laws of California.

Provider Signature: _______________
Client Signature: _______________
""",
        "field_schema": [
            {"name": "provider_name", "type": "string", "required": True},
            {"name": "client_name", "type": "string", "required": True},
            {"name": "contract_date", "type": "string", "required": True},
            {"name": "effective_date", "type": "string", "required": True},
            {"name": "monthly_fee", "type": "string", "required": True},
            {"name": "governing_law", "type": "string", "required": True},
        ],
        "extraction_instructions": (
            "effective_date = 30 days after execution on March 10, 2024 = April 9, 2024. "
            "governing_law is the jurisdiction state mentioned under JURISDICTION."
        ),
        "expected_fields": {
            "provider_name": "BlueWave Consulting LLC",
            "client_name": "Sterling Financial Group",
            "contract_date": "March 10, 2024",
            "effective_date": "April 9, 2024",
            "monthly_fee": "$8,500",
            "governing_law": "California",
        },
    },
    {
        "document_type": "contract",
        "raw_text": """
INDEPENDENT CONTRACTOR AGREEMENT

This Agreement is made as of January 15, 2024.

Between: NovaTech Systems Inc. ("Company") and Rajan Mehta ("Contractor")

PROJECT: Development of the NovaTech Customer Portal (v3.0)

DELIVERABLES
Phase 1 — UI/UX Design and Prototyping
Phase 2 — Backend API development
Phase 3 — Testing, QA, and deployment

PAYMENT STRUCTURE
Fixed project fee: $75,000 USD
Payment schedule:
  - 30% upon signature: $22,500
  - 40% at Phase 2 completion: $30,000
  - 30% upon delivery: $22,500

TERM
Work commences 14 days after execution of this Agreement and is expected to be
completed within 6 months.

INTELLECTUAL PROPERTY
All work product created under this Agreement shall be the sole property of NovaTech Systems Inc.

JURISDICTION: Texas

Executed: January 15, 2024
""",
        "field_schema": [
            {"name": "company_name", "type": "string", "required": True},
            {"name": "contractor_name", "type": "string", "required": True},
            {"name": "contract_date", "type": "string", "required": True},
            {"name": "effective_date", "type": "string", "required": True},
            {"name": "total_fee", "type": "string", "required": True},
            {"name": "governing_law", "type": "string", "required": True},
        ],
        "extraction_instructions": (
            "effective_date = 14 days after January 15, 2024 = January 29, 2024. "
            "total_fee is the fixed project fee (not individual payment milestones)."
        ),
        "expected_fields": {
            "company_name": "NovaTech Systems Inc.",
            "contractor_name": "Rajan Mehta",
            "contract_date": "January 15, 2024",
            "effective_date": "January 29, 2024",
            "total_fee": "$75,000",
            "governing_law": "Texas",
        },
    },
]

HARD_DOCUMENTS = [
    {
        "document_type": "technical_report",
        "raw_text": """
QUARTERLY PERFORMANCE REPORT — CLOUD INFRASTRUCTURE DIVISION
Period: Q4 2023 (October 1 – December 31, 2023)
Prepared by: Infrastructure Analytics Team
Classification: Internal — Restricted

EXECUTIVE SUMMARY
The Cloud Infrastructure Division achieved 99.71% uptime across all production
systems during Q4 2023, exceeding the contractual SLA target of 99.5%.
Total cloud expenditure for the quarter was $2,847,320, representing a 12.3%
increase over Q3 2023 ($2,535,800).

SECTION 1: INCIDENT SUMMARY
Total incidents reported in Q4: 47
  — Critical (P1): 3 incidents
  — High (P2): 12 incidents
  — Medium (P3): 21 incidents
  — Low (P4): 11 incidents

Mean Time to Resolution (MTTR):
  — P1: 4.2 hours
  — P2: 11.6 hours
  — P3: 28.4 hours

The three P1 incidents were: database replication lag (Oct 14), CDN edge
failure in EU-West region (Nov 22), and an authentication service outage
(Dec 5). The authentication outage is separately tracked in Security Report SR-2023-041.
Cross-reference SR-2023-041 for full root-cause analysis of the Dec 5 event.

SECTION 2: CAPACITY UTILISATION
Peak CPU utilisation (Q4): 73.4% (recorded November 18, 2023)
Average CPU utilisation: 51.2%
Peak Memory utilisation: 81.9% (recorded November 18, 2023)
Average Memory utilisation: 62.7%

Storage consumed (end of Q4): 487 TB of 600 TB provisioned (81.2% utilisation)
Projected storage exhaustion at current growth rate: Q2 2025

SECTION 3: COST ANALYSIS
Top 3 cost drivers in Q4:
  1. Compute (EC2/VMs): $1,421,660 (49.9% of total)
  2. Storage (S3/Blob): $712,000 (25.0% of total)
  3. Data Transfer: $427,098 (15.0% of total)

Q3 vs Q4 comparison: Total spend increased $311,520 (+12.3%).
Primary driver was a 23% increase in data transfer costs due to new EU
customer onboarding in October and November.

SECTION 4: RECOMMENDATIONS
  1. Provision additional 200 TB storage by Q2 2024 to avoid exhaustion.
  2. Implement CDN pre-warming for EU region to prevent recurrence of Nov 22 incident.
  3. Evaluate Reserved Instances for top 15 EC2 types to reduce compute spend 18-22%.
""",
        "field_schema": [
            {"name": "report_period", "type": "string", "required": True},
            {"name": "total_expenditure", "type": "string", "required": True},
            {"name": "uptime_percentage", "type": "string", "required": True},
            {"name": "critical_incidents_count", "type": "integer", "required": True},
            {"name": "peak_cpu_utilisation", "type": "string", "required": True},
            {"name": "storage_utilisation_percent", "type": "string", "required": True},
            {"name": "data_transfer_cost", "type": "string", "required": True},
            {"name": "security_report_reference", "type": "string", "required": True},
            {"name": "q3_expenditure", "type": "string", "required": False},
            {"name": "projected_storage_exhaustion_quarter", "type": "string", "required": False},
        ],
        "extraction_instructions": (
            "security_report_reference requires cross-referencing the incident description in "
            "Section 1 with the mention of a separate security report. "
            "q3_expenditure is computable from the total and the increase percentage, OR directly "
            "stated in parentheses — use the directly stated value. "
            "projected_storage_exhaustion_quarter is stated at the end of Section 2."
        ),
        "expected_fields": {
            "report_period": "Q4 2023",
            "total_expenditure": "$2,847,320",
            "uptime_percentage": "99.71%",
            "critical_incidents_count": "3",
            "peak_cpu_utilisation": "73.4%",
            "storage_utilisation_percent": "81.2%",
            "data_transfer_cost": "$427,098",
            "security_report_reference": "SR-2023-041",
            "q3_expenditure": "$2,535,800",
            "projected_storage_exhaustion_quarter": "Q2 2025",
        },
        "absent_fields": [],
        "cross_reference_fields": ["security_report_reference"],
        "ambiguous_fields": ["q3_expenditure"],
    },
    {
        "document_type": "technical_report",
        "raw_text": """
ANNUAL SECURITY AUDIT REPORT
Organisation: Meridian Health Systems
Audit Period: January 1 – December 31, 2023
Report Classification: Confidential
Auditor: SecureAssess Partners LLP

SECTION A: SCOPE AND METHODOLOGY
This audit assessed the organisation's compliance with HIPAA Security Rule
requirements across 14 control domains. Assessment methodology combined
automated scanning (Qualys, Nessus), manual penetration testing, and
staff interviews. Total assets in scope: 1,247 endpoints.

SECTION B: FINDINGS SUMMARY
Total findings: 89
  Critical: 7
  High: 23
  Medium: 41
  Low: 18

Of the 7 critical findings, 5 have been remediated as of the report date.
The 2 remaining critical findings are documented in Remediation Plan RP-2024-003.
Cross-reference RP-2024-003 for remediation timelines and ownership.

SECTION C: COMPLIANCE STATUS
HIPAA compliance score (this audit): 71.4%
Prior audit score (2022): 68.1%
Improvement: +3.3 percentage points

Controls fully compliant: 9 of 14
Controls partially compliant: 4 of 14
Controls non-compliant: 1 of 14

The single non-compliant control is Access Control (§ 164.312(a)(1)).
Root cause: Legacy EHR systems cannot enforce multi-factor authentication.
Compensating control implemented: network segmentation + enhanced logging.

SECTION D: RISK RATINGS
Overall organisation risk level: HIGH
Justification: The two unresolved critical findings, combined with the
non-compliant access control domain, place the organisation at elevated risk
of a HIPAA-reportable breach.

SECTION E: RECOMMENDATIONS
  Priority 1: Complete remediation of RP-2024-003 items by March 31, 2024.
  Priority 2: Begin EHR system modernisation programme by Q3 2024.
  Priority 3: Increase security awareness training frequency to quarterly.

Audit signed off: January 15, 2024
Lead Auditor: Dr. Anika Sharma (CISSP, CISM)
""",
        "field_schema": [
            {"name": "organisation_name", "type": "string", "required": True},
            {"name": "audit_period", "type": "string", "required": True},
            {"name": "total_findings", "type": "integer", "required": True},
            {"name": "critical_findings_count", "type": "integer", "required": True},
            {"name": "compliance_score", "type": "string", "required": True},
            {"name": "remediation_plan_reference", "type": "string", "required": True},
            {"name": "overall_risk_level", "type": "string", "required": True},
            {"name": "lead_auditor", "type": "string", "required": True},
            {"name": "non_compliant_control", "type": "string", "required": False},
            {"name": "legacy_system_issue", "type": "string", "required": False},
        ],
        "extraction_instructions": (
            "remediation_plan_reference requires reading Section B carefully — the plan "
            "ID is only mentioned in the context of unresolved critical findings. "
            "non_compliant_control is a specific HIPAA control section — include the section reference. "
            "legacy_system_issue describes the root cause of non-compliance."
        ),
        "expected_fields": {
            "organisation_name": "Meridian Health Systems",
            "audit_period": "January 1 – December 31, 2023",
            "total_findings": "89",
            "critical_findings_count": "7",
            "compliance_score": "71.4%",
            "remediation_plan_reference": "RP-2024-003",
            "overall_risk_level": "HIGH",
            "lead_auditor": "Dr. Anika Sharma",
            "non_compliant_control": "Access Control",
            "legacy_system_issue": "Legacy EHR systems cannot enforce multi-factor authentication",
        },
        "absent_fields": [],
        "cross_reference_fields": ["remediation_plan_reference"],
        "ambiguous_fields": ["non_compliant_control", "legacy_system_issue"],
    },
    {
        "document_type": "legal_brief",
        "raw_text": """
LEGAL MEMORANDUM

To: Senior Partner
From: Associate, Litigation Department
Date: February 20, 2024
Re: Preliminary Assessment — Meridian v. Apex Software Corp (Case No. 2024-CV-0882)

FACTS
Plaintiff Meridian Holdings LLC ("Meridian") alleges that defendant Apex Software Corp
("Apex") breached a SaaS agreement by failing to meet contractual uptime guarantees.
The agreement (executed June 15, 2022) guaranteed 99.9% monthly uptime. Meridian claims
Apex's platform experienced three outages totalling 187 hours of downtime in calendar year 2023.
At the agreed service credit rate of $500/hour, Meridian claims $93,500 in credits.
Apex disputes the outage duration, claiming internal logs show only 122 hours of downtime,
which would reduce credits to $61,000.

The agreement's data retention clause required Apex to preserve system logs for 24 months.
These logs are critical to the dispute. Apex has confirmed that relevant logs exist but has
not produced them despite a preservation notice issued January 10, 2024.

LEGAL ISSUES
1. Was the uptime SLA materially breached?
2. Does Apex's failure to produce logs constitute a discovery violation?
3. What is the applicable statute of limitations for breach of SaaS contract in New York?
   — New York CPLR § 213 provides a 6-year limitations period for written contracts.

PRELIMINARY ASSESSMENT
The uptime dispute hinges entirely on the log evidence. Plaintiff's claimed 187 hours
versus defendant's 122 hours represents a $32,500 discrepancy. The preservation notice
creates a strong spoliation argument if logs are not produced within 30 days of notice
(i.e., by February 9, 2024 — already passed as of this memo's date).

INTENTIONALLY ABSENT: The specific court venue has not been determined and is not
recorded in any current filing. Do not extract a venue field.

RECOMMENDATION
File a motion to compel production of logs. Simultaneously pursue mediation to avoid
trial, given the relatively small dollar amount at dispute.

Confidential — Attorney-Client Privilege
""",
        "field_schema": [
            {"name": "case_number", "type": "string", "required": True},
            {"name": "plaintiff_name", "type": "string", "required": True},
            {"name": "defendant_name", "type": "string", "required": True},
            {"name": "contract_date", "type": "string", "required": True},
            {"name": "plaintiff_claimed_credits", "type": "string", "required": True},
            {"name": "statute_of_limitations_years", "type": "string", "required": True},
            {"name": "preservation_notice_date", "type": "string", "required": True},
            {"name": "court_venue", "type": "string", "required": False},
            {"name": "log_retention_period", "type": "string", "required": True},
            {"name": "defendant_disputed_credits", "type": "string", "required": True},
        ],
        "extraction_instructions": (
            "court_venue is intentionally absent from this document — answer 'not_present'. "
            "statute_of_limitations_years requires reading the legal issues section. "
            "log_retention_period is stated in the facts section as a contractual clause. "
            "defendant_disputed_credits requires computing: 122 hours × $500 = $61,000."
        ),
        "expected_fields": {
            "case_number": "2024-CV-0882",
            "plaintiff_name": "Meridian Holdings LLC",
            "defendant_name": "Apex Software Corp",
            "contract_date": "June 15, 2022",
            "plaintiff_claimed_credits": "$93,500",
            "statute_of_limitations_years": "6",
            "preservation_notice_date": "January 10, 2024",
            "court_venue": "not_present",
            "log_retention_period": "24 months",
            "defendant_disputed_credits": "$61,000",
        },
        "absent_fields": ["court_venue"],
        "cross_reference_fields": ["statute_of_limitations_years", "defendant_disputed_credits"],
        "ambiguous_fields": ["statute_of_limitations_years"],
    },
]


# ---------------------------------------------------------------------------
# Task Specs
# ---------------------------------------------------------------------------

TASK_SPECS: List[TaskSpec] = [
    TaskSpec(
        id="easy_docextract_task",
        display_name="Structured Invoice Field Extraction",
        description=(
            "Extract 3 clearly labelled fields (invoice_number, total_amount, due_date) "
            "from a structured invoice document. All fields are explicitly stated with "
            "clear labels. No inference or cross-referencing is required."
        ),
        difficulty="easy",
        max_steps=5,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="medium_docextract_task",
        display_name="Contract Field Extraction with Inference",
        description=(
            "Extract 6 fields from a semi-structured contract. Some fields are clearly "
            "stated; 2 require inference from context (e.g., effective_date derived from "
            "signed date plus an activation period stated in the contract text)."
        ),
        difficulty="medium",
        max_steps=8,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="hard_docextract_task",
        display_name="Multi-Section Technical Report Extraction",
        description=(
            "Extract up to 10 fields from a multi-section technical document. "
            "Includes cross-references between sections, ambiguous terminology, "
            "fields requiring computation, and intentionally absent fields "
            "(correct answer: 'not_present'). High precision required."
        ),
        difficulty="hard",
        max_steps=12,
        reward_threshold=0.5,
    ),
]


# ---------------------------------------------------------------------------
# Fuzzy Matching Helpers
# ---------------------------------------------------------------------------

def _fuzzy_field_score(extracted: str, expected: str) -> float:
    """
    Compute a granular similarity score between extracted and expected field values.

    Uses token_set_ratio for robustness against word order and partial matches.
    Score is smoothly interpolated to produce granular values (no step jumps):
      >= 95 → 1.0
      85-95 → linear 0.70–1.0
      70-85 → linear 0.40–0.70
      50-70 → linear 0.10–0.40
      < 50  → 0.0

    Args:
        extracted: The value the agent extracted.
        expected: The correct expected value.

    Returns:
        Float similarity score in [0.0, 1.0].
    """
    if not extracted or not expected:
        return 0.0

    extracted_str = str(extracted).strip().lower()
    expected_str = str(expected).strip().lower()

    # Exact match
    if extracted_str == expected_str:
        return 1.0

    # For "not_present" fields — must be exact
    if expected_str == "not_present":
        return 1.0 if extracted_str in ("not_present", "n/a", "not present", "absent", "none") else 0.0

    ratio = fuzz.token_set_ratio(extracted_str, expected_str)

    # Smooth linear interpolation to eliminate step-jump binary scoring
    if ratio >= 95:
        return 1.0
    elif ratio >= 85:
        # Linear: 85→0.70, 95→1.0
        return 0.70 + (ratio - 85) / 10.0 * 0.30
    elif ratio >= 70:
        # Linear: 70→0.40, 85→0.70
        return 0.40 + (ratio - 70) / 15.0 * 0.30
    elif ratio >= 50:
        # Linear: 50→0.10, 70→0.40
        return 0.10 + (ratio - 50) / 20.0 * 0.30
    else:
        return 0.0


def _validate_field_type(value: Any, expected_type: str) -> bool:
    """
    Validate that an extracted value conforms to the expected type.

    Args:
        value: The extracted value.
        expected_type: 'string', 'integer', or 'float'.

    Returns:
        True if the value matches the expected type, False otherwise.
    """
    if expected_type == "integer":
        try:
            int(str(value).replace(",", "").strip())
            return True
        except ValueError:
            return False
    elif expected_type == "float":
        try:
            float(str(value).replace(",", "").replace("$", "").strip())
            return True
        except ValueError:
            return False
    return True  # string always valid


# ---------------------------------------------------------------------------
# Grader Functions
# ---------------------------------------------------------------------------

def easy_docextract_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the easy document extraction task.

    Scoring decomposition (3 required fields, per-field F1):
      - format_score (0.15): extracted_fields dict present with attempted fields?
      - accuracy_score (0.50): mean fuzzy match score across all 3 fields
      - completeness_score (0.25): proportion of required fields attempted
      - efficiency_score (0.10): step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 5)

    if not actions:
        return 0.05

    last_action = actions[-1]
    extracted: dict = last_action.get("extracted_fields", {})
    confidence: dict = last_action.get("confidence_scores", {})

    expected: dict = scenario.get("expected_fields", {})
    field_schema: List[dict] = scenario.get("field_schema", [])
    required_fields = [f["name"] for f in field_schema if f.get("required", True)]

    # Format score
    has_dict = isinstance(extracted, dict) and len(extracted) > 0
    has_confidence = isinstance(confidence, dict) and len(confidence) > 0
    format_score = 0.7 * has_dict + 0.3 * has_confidence

    # Accuracy score: per-field fuzzy match
    field_scores = []
    for field_name in required_fields:
        extracted_val = str(extracted.get(field_name, "")).strip()
        expected_val = str(expected.get(field_name, "")).strip()
        score = _fuzzy_field_score(extracted_val, expected_val)
        field_scores.append(score)

    accuracy_score = sum(field_scores) / len(field_scores) if field_scores else 0.0

    # Completeness score: proportion of required fields attempted
    attempted = sum(1 for f in required_fields if extracted.get(f, ""))
    completeness_score = attempted / len(required_fields) if required_fields else 0.0

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score,
        DOCEXTRACT_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def medium_docextract_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the medium contract extraction task.

    Scoring decomposition (6 fields, some requiring inference):
      - format_score (0.15): dict with confidence scores? notes present?
      - accuracy_score (0.50): per-field fuzzy match with type validation bonus
      - completeness_score (0.25): fields attempted / total + type correctness
      - efficiency_score (0.10): step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 8)

    if not actions:
        return 0.03

    last_action = actions[-1]
    extracted: dict = last_action.get("extracted_fields", {})
    confidence: dict = last_action.get("confidence_scores", {})
    notes: str = last_action.get("notes", "")

    expected: dict = scenario.get("expected_fields", {})
    field_schema: List[dict] = scenario.get("field_schema", [])
    required_fields = [f for f in field_schema if f.get("required", True)]
    all_fields = field_schema

    # Format score
    has_dict = isinstance(extracted, dict) and len(extracted) >= 3
    has_confidence = isinstance(confidence, dict) and len(confidence) >= 3
    has_notes = len(str(notes).strip()) > 20
    format_score = 0.4 * has_dict + 0.4 * has_confidence + 0.2 * has_notes

    # Accuracy score: per-field with type validation
    field_scores = []
    type_score_total = 0.0
    for field_def in all_fields:
        fname = field_def["name"]
        ftype = field_def.get("type", "string")
        extracted_val = extracted.get(fname, "")
        expected_val = str(expected.get(fname, "")).strip()

        similarity = _fuzzy_field_score(str(extracted_val).strip(), expected_val)
        field_scores.append(similarity * 0.8)

        if extracted_val and _validate_field_type(extracted_val, ftype):
            type_score_total += 0.2
        elif similarity > 0:
            type_score_total += 0.0

    base_accuracy = sum(field_scores) / len(field_scores) if field_scores else 0.0
    type_bonus = type_score_total / len(all_fields) if all_fields else 0.0
    accuracy_score = clamp(base_accuracy + type_bonus)

    # Completeness score
    required_names = [f["name"] for f in required_fields]
    attempted_required = sum(1 for f in required_names if extracted.get(f, ""))
    completeness_score = attempted_required / len(required_names) if required_names else 0.0
    # +0.1 bonus if all fields attempted
    if len(extracted) >= len(all_fields):
        completeness_score = min(completeness_score + 0.1, 1.0)

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score,
        DOCEXTRACT_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def hard_docextract_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the hard multi-section technical report task.

    Scoring decomposition:
      - format_score (0.15): structured output with confidence + notes?
      - accuracy_score (0.50): field-level F1 weighted by field type:
          - Standard fields: fuzzy match (0.5 weight total)
          - 'not_present' absent fields: exact not_present answer (0.2 weight)
          - Cross-reference fields: fuzzy match with extra weight (0.2 weight)
          - Notes quality for ambiguous fields (0.1 weight)
      - completeness_score (0.25): proportion of all fields attempted
      - efficiency_score (0.10): step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 12)

    if not actions:
        return 0.02

    last_action = actions[-1]
    extracted: dict = last_action.get("extracted_fields", {})
    confidence: dict = last_action.get("confidence_scores", {})
    notes: str = last_action.get("notes", "")

    expected: dict = scenario.get("expected_fields", {})
    field_schema: List[dict] = scenario.get("field_schema", [])
    absent_fields: List[str] = scenario.get("absent_fields", [])
    cross_ref_fields: List[str] = scenario.get("cross_reference_fields", [])
    ambiguous_fields: List[str] = scenario.get("ambiguous_fields", [])

    all_field_names = [f["name"] for f in field_schema]

    # Format score
    has_extracted = isinstance(extracted, dict) and len(extracted) >= 5
    has_confidence = isinstance(confidence, dict) and len(confidence) >= 5
    has_notes = len(str(notes).strip()) > 30
    format_score = 0.35 * has_extracted + 0.35 * has_confidence + 0.30 * has_notes

    # Accuracy breakdown
    standard_fields = [
        f for f in all_field_names
        if f not in absent_fields and f not in cross_ref_fields
    ]

    # Standard fields (0.5 share of accuracy)
    std_scores = []
    for fname in standard_fields:
        ev = str(extracted.get(fname, "")).strip()
        exp = str(expected.get(fname, "")).strip()
        std_scores.append(_fuzzy_field_score(ev, exp))
    std_score = sum(std_scores) / len(std_scores) if std_scores else 0.0

    # Absent field correctness (0.2 share)
    absent_scores = []
    for fname in absent_fields:
        ev = str(extracted.get(fname, "")).strip().lower()
        correct = ev in ("not_present", "not present", "n/a", "absent", "none", "")
        absent_scores.append(1.0 if correct else 0.0)
    absent_score = sum(absent_scores) / len(absent_scores) if absent_scores else 1.0

    # Cross-reference field accuracy (0.2 share)
    xref_scores = []
    for fname in cross_ref_fields:
        ev = str(extracted.get(fname, "")).strip()
        exp = str(expected.get(fname, "")).strip()
        xref_scores.append(_fuzzy_field_score(ev, exp))
    xref_score = sum(xref_scores) / len(xref_scores) if xref_scores else 1.0

    # Notes quality for ambiguous fields (0.1 share)
    notes_lower = str(notes).lower()
    ambig_mention_score = 0.0
    if ambiguous_fields:
        mentions = sum(1 for f in ambiguous_fields if f.lower() in notes_lower)
        ambig_mention_score = mentions / len(ambiguous_fields)

    accuracy_score = clamp(
        0.50 * std_score
        + 0.20 * absent_score
        + 0.20 * xref_score
        + 0.10 * ambig_mention_score
    )

    # Completeness
    attempted = sum(1 for f in all_field_names if extracted.get(f, "") != "")
    completeness_score = attempted / len(all_field_names) if all_field_names else 0.0

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score,
        DOCEXTRACT_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


# ---------------------------------------------------------------------------
# DocExtractEnv Class
# ---------------------------------------------------------------------------

class DocExtractEnv(BaseEnv):
    """
    Document Extraction Environment.

    Presents the agent with unstructured or semi-structured documents and
    asks it to extract specified fields of escalating complexity. Uses
    fuzzy string matching for grading to accommodate minor formatting
    variations while still penalising clearly wrong extractions.

    Tasks:
        easy_docextract_task: 3-field structured invoice (max 5 steps)
        medium_docextract_task: 6-field contract with inferred fields (max 8 steps)
        hard_docextract_task: 10-field technical report with cross-refs and absent fields (max 12 steps)
    """

    ENV_NAME = "docextract"
    ENV_DISPLAY_NAME = "Document Extraction Environment"
    ENV_DESCRIPTION = (
        "Agent extracts structured fields from unstructured documents of "
        "increasing complexity. Tests reading comprehension, structured "
        "output generation, and the ability to handle absent or inferred fields."
    )

    def __init__(self) -> None:
        """Initialise docextract environment with empty episode state."""
        self._episode_id: Optional[str] = None
        self._task_name: Optional[str] = None
        self._step_number: int = 0
        self._current_scenario: Optional[dict] = None
        self._current_observation: Optional[dict] = None
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._actions: List[dict] = []
        self._max_steps: int = 5

    @property
    def tasks(self) -> List[TaskSpec]:
        """Return all task specs for this environment."""
        return TASK_SPECS

    def _get_max_steps(self, task_name: str) -> int:
        """Return max_steps for the given task."""
        return {
            "easy_docextract_task": 5,
            "medium_docextract_task": 8,
            "hard_docextract_task": 12,
        }.get(task_name, 5)

    def _select_scenario(self, task_name: str) -> dict:
        """Select a random scenario for the given task."""
        if task_name == "easy_docextract_task":
            return random.choice(EASY_DOCUMENTS)
        elif task_name == "medium_docextract_task":
            return random.choice(MEDIUM_DOCUMENTS)
        elif task_name == "hard_docextract_task":
            return random.choice(HARD_DOCUMENTS)
        else:
            raise ValueError(f"Unknown task for DocExtractEnv: '{task_name}'")

    def _build_observation(self, scenario: dict) -> dict:
        """Build the observation dict from a scenario template."""
        return {
            "raw_text": scenario["raw_text"],
            "document_type": scenario["document_type"],
            "field_schema": scenario["field_schema"],
            "extraction_instructions": scenario["extraction_instructions"],
        }

    async def reset(self, task_name: str) -> ObservationResult:
        """
        Begin a new document extraction episode.

        Args:
            task_name: One of 'easy_docextract_task', 'medium_docextract_task',
                       'hard_docextract_task'.

        Returns:
            ObservationResult with the document as the initial observation.

        Raises:
            ValueError: If task_name is not valid for this environment.
        """
        valid_tasks = {t.id for t in self.tasks}
        if task_name not in valid_tasks:
            raise ValueError(
                f"Invalid task '{task_name}' for DocExtractEnv. Valid: {valid_tasks}"
            )

        self._episode_id = str(uuid.uuid4())
        self._task_name = task_name
        self._step_number = 0
        self._cumulative_reward = 0.0
        self._done = False
        self._actions = []
        self._max_steps = self._get_max_steps(task_name)
        self._current_scenario = self._select_scenario(task_name)
        self._current_observation = self._build_observation(self._current_scenario)

        return ObservationResult(
            observation=self._current_observation,
            task_name=task_name,
            step_number=0,
            episode_id=self._episode_id,
        )

    async def step(self, action: Action) -> StepResult:
        """
        Process the agent's document extraction action.

        Extracts extracted_fields, confidence_scores, and notes from payload.
        Runs the appropriate grader and returns a structured step result.

        Args:
            action: Agent action with extraction payload.

        Returns:
            StepResult with reward, done flag, and grader info.
        """
        if self._episode_id is None:
            return StepResult(
                observation={},
                reward=0.01,
                done=True,
                error="No active episode. Call /reset first.",
            )

        if self._done:
            return StepResult(
                observation=self._current_observation or {},
                reward=0.01,
                done=True,
                error="Episode already complete.",
            )

        self._step_number += 1

        payload = action.payload
        extract_action = {
            "extracted_fields": payload.get("extracted_fields", {}),
            "confidence_scores": payload.get("confidence_scores", {}),
            "notes": str(payload.get("notes", "")),
        }
        self._actions.append(extract_action)

        trajectory = {
            "actions": self._actions,
            "scenario": self._current_scenario,
            "steps_used": self._step_number,
            "max_steps": self._max_steps,
        }

        task = self._task_name
        if task == "easy_docextract_task":
            reward = easy_docextract_grader(trajectory)
        elif task == "medium_docextract_task":
            reward = medium_docextract_grader(trajectory)
        elif task == "hard_docextract_task":
            reward = hard_docextract_grader(trajectory)
        else:
            reward = 0.01

        self._cumulative_reward += reward
        self._done = self._step_number >= self._max_steps or reward >= 0.7

        info = {
            "task": task,
            "step": self._step_number,
            "max_steps": self._max_steps,
            "fields_attempted": len(extract_action.get("extracted_fields", {})),
            "cumulative_reward": round(self._cumulative_reward, 4),
        }

        return StepResult(
            observation=self._current_observation or {},
            reward=round(reward, 4),
            done=self._done,
            info=info,
            error=None,
        )

    async def state(self) -> StateSnapshot:
        """Return current episode state snapshot."""
        if self._episode_id is None:
            raise RuntimeError("No active episode. Call /reset first.")
        return StateSnapshot(
            env_name=self.ENV_NAME,
            task_name=self._task_name or "",
            step_number=self._step_number,
            episode_id=self._episode_id,
            current_observation=self._current_observation or {},
            cumulative_reward=round(self._cumulative_reward, 4),
            done=self._done,
        )
