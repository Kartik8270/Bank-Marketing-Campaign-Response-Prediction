-- 1. Overall response rate
SELECT COUNT(*) AS customers, ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank;

-- 2. Response by job
SELECT job, COUNT(*) AS customers, ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank
GROUP BY job
ORDER BY response_pct DESC;

-- 3. Response by age group
SELECT CASE
           WHEN age < 30 THEN 'under 30'
           WHEN age < 45 THEN '30-44'
           WHEN age < 60 THEN '45-59'
           ELSE '60+'
       END AS age_group,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank
GROUP BY age_group
ORDER BY response_pct DESC;

-- 4. Response by number of contacts
WITH c AS (
    SELECT CASE WHEN campaign >= 5 THEN '5+' ELSE CAST(campaign AS TEXT) END AS contacts, y
    FROM bank
)
SELECT contacts, COUNT(*) AS customers, ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM c
GROUP BY contacts
ORDER BY contacts;

-- 5. Top 3 jobs within each education level (minimum 200 customers per group)
WITH s AS (
    SELECT education, job, COUNT(*) AS customers, 100.0 * AVG(y = 'yes') AS pct
    FROM bank
    GROUP BY education, job
    HAVING COUNT(*) >= 200
),
r AS (
    SELECT *, RANK() OVER (PARTITION BY education ORDER BY pct DESC) AS rnk
    FROM s
)
SELECT education, job, customers, ROUND(pct, 2) AS response_pct, rnk
FROM r
WHERE rnk <= 3
ORDER BY education, rnk;

-- 6. Response by month
SELECT month, COUNT(*) AS customers, ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank
GROUP BY month
ORDER BY CASE month
             WHEN 'jan' THEN 1
             WHEN 'feb' THEN 2
             WHEN 'mar' THEN 3
             WHEN 'apr' THEN 4
             WHEN 'may' THEN 5
             WHEN 'jun' THEN 6
             WHEN 'jul' THEN 7
             WHEN 'aug' THEN 8
             WHEN 'sep' THEN 9
             WHEN 'oct' THEN 10
             WHEN 'nov' THEN 11
             WHEN 'dec' THEN 12
         END;

-- 7. Response by previous campaign outcome
SELECT poutcome, COUNT(*) AS customers, ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank
GROUP BY poutcome
ORDER BY response_pct DESC;

-- 8. Response by balance group (balance values are in the dataset's currency units)
SELECT CASE
           WHEN balance < 0 THEN 'negative'
           WHEN balance = 0 THEN '0'
           WHEN balance < 1000 THEN '1-999'
           WHEN balance < 5000 THEN '1000-4999'
           ELSE '5000+'
       END AS balance_group,
       COUNT(*) AS customers,
       ROUND(100.0 * AVG(y = 'yes'), 2) AS response_pct
FROM bank
GROUP BY balance_group
ORDER BY CASE balance_group
             WHEN 'negative' THEN 1
             WHEN '0' THEN 2
             WHEN '1-999' THEN 3
             WHEN '1000-4999' THEN 4
             WHEN '5000+' THEN 5
         END;
