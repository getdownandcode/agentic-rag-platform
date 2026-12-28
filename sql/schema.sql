CREATE TABLE IF NOT EXISTS financials (
    company text NOT NULL CHECK (length(btrim(company)) > 0),
    year integer NOT NULL CHECK (year BETWEEN 1900 AND 2100),
    revenue numeric(24, 6) NOT NULL,
    operating_profit numeric(24, 6) NOT NULL,
    currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    unit text NOT NULL CHECK (length(btrim(unit)) > 0),
    PRIMARY KEY (company, year)
);
