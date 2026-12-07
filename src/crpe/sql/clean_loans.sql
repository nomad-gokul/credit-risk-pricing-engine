-- Builds the clean `loans` table from the raw Lending Club extract.
-- Only fields known at application time are kept as model inputs; outcome fields
-- (payments, recoveries, status) are kept separately and never used as features.

CREATE OR REPLACE TABLE loans AS
WITH raw AS (
    SELECT *
    FROM raw_loans
    WHERE id IS NOT NULL
      AND TRY_CAST(loan_amnt AS DOUBLE) IS NOT NULL      -- drops footer/summary rows
)
SELECT
    CAST(id AS VARCHAR)                                         AS loan_id,
    STRPTIME(issue_d, '%b-%Y')::DATE                            AS issue_date,
    YEAR(STRPTIME(issue_d, '%b-%Y'))                            AS vintage,

    -- ---------- application-time information (model inputs) ----------
    CAST(loan_amnt AS DOUBLE)                                   AS loan_amnt,
    CAST(TRIM(REPLACE(term, 'months', '')) AS INTEGER)          AS term_months,
    CASE
        WHEN emp_length IS NULL OR emp_length = 'n/a' THEN NULL
        WHEN emp_length LIKE '<%' THEN 0
        ELSE CAST(REGEXP_EXTRACT(emp_length, '(\d+)') AS INTEGER)
    END                                                         AS emp_length_years,
    UPPER(home_ownership)                                       AS home_ownership,
    CAST(annual_inc AS DOUBLE)                                  AS annual_inc,
    verification_status                                         AS verification_status,
    purpose                                                     AS purpose,
    CAST(dti AS DOUBLE)                                         AS dti,
    CAST(delinq_2yrs AS DOUBLE)                                 AS delinq_2yrs,
    (CAST(fico_range_low AS DOUBLE) + CAST(fico_range_high AS DOUBLE)) / 2.0 AS fico,
    CAST(inq_last_6mths AS DOUBLE)                              AS inq_last_6mths,
    CAST(mths_since_last_delinq AS DOUBLE)                      AS mths_since_last_delinq,
    CAST(open_acc AS DOUBLE)                                    AS open_acc,
    CAST(pub_rec AS DOUBLE)                                     AS pub_rec,
    CAST(revol_bal AS DOUBLE)                                   AS revol_bal,
    CAST(revol_util AS DOUBLE)                                  AS revol_util,
    CAST(total_acc AS DOUBLE)                                   AS total_acc,
    DATE_DIFF('month', STRPTIME(earliest_cr_line, '%b-%Y')::DATE,
                       STRPTIME(issue_d, '%b-%Y')::DATE)        AS credit_history_months,
    CAST(mort_acc AS DOUBLE)                                    AS mort_acc,
    CAST(pub_rec_bankruptcies AS DOUBLE)                        AS pub_rec_bankruptcies,
    CAST(acc_open_past_24mths AS DOUBLE)                        AS acc_open_past_24mths,
    CAST(bc_util AS DOUBLE)                                     AS bc_util,
    CAST(percent_bc_gt_75 AS DOUBLE)                            AS percent_bc_gt_75,
    CAST(mths_since_recent_inq AS DOUBLE)                       AS mths_since_recent_inq,
    CAST(num_actv_rev_tl AS DOUBLE)                             AS num_actv_rev_tl,
    CAST(total_rev_hi_lim AS DOUBLE)                            AS total_rev_hi_lim,
    CAST(loan_amnt AS DOUBLE) / NULLIF(CAST(annual_inc AS DOUBLE), 0) AS loan_to_income,
    application_type                                            AS application_type,

    -- ---------- the lender's own pricing (kept for comparison, NOT a model input) ----------
    CAST(REPLACE(CAST(int_rate AS VARCHAR), '%', '') AS DOUBLE) / 100.0 AS lc_int_rate,
    grade                                                       AS lc_grade,
    CAST(installment AS DOUBLE)                                 AS installment,

    -- ---------- outcome information (labels, LGD and realised profit only) ----------
    loan_status,
    CAST(funded_amnt AS DOUBLE)                                 AS funded_amnt,
    CAST(total_pymnt AS DOUBLE)                                 AS total_pymnt,
    CAST(total_rec_prncp AS DOUBLE)                             AS total_rec_prncp,
    CAST(recoveries AS DOUBLE)                                  AS recoveries,
    CAST(collection_recovery_fee AS DOUBLE)                     AS collection_recovery_fee,
    TRY_STRPTIME(last_pymnt_d, '%b-%Y')::DATE                   AS last_pymnt_date,
    (loan_status LIKE '%Charged Off%' OR loan_status = 'Default') AS is_defaulted
FROM raw;

-- Label: bad = defaulted, with the last payment inside the performance window
-- (i.e. the borrower stopped paying within the first N months). Only loans that
-- have been observed for the full window receive a label.
CREATE OR REPLACE TABLE labelled AS
SELECT
    l.*,
    CASE
        WHEN is_defaulted AND (last_pymnt_date IS NULL
             OR DATE_DIFF('month', issue_date, last_pymnt_date) < $window) THEN 1
        ELSE 0
    END AS bad
FROM loans l
WHERE issue_date <= (SELECT MAX(last_pymnt_date) FROM loans) - TO_MONTHS($window + 3);
