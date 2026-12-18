PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS plans (
    plan_id TEXT PRIMARY KEY NOT NULL,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS subscribers (
    subscriber_id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL REFERENCES plans(plan_id),
    contract TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_charges_inr REAL NOT NULL,
    support_calls_30d INTEGER NOT NULL DEFAULT 0,
    autopay INTEGER NOT NULL,
    signup_date TEXT,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL,
    churned INTEGER NOT NULL,
    country TEXT NOT NULL DEFAULT 'India'
);
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY NOT NULL,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY NOT NULL,
    subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL REFERENCES agents(agent_id),
    resolution_hours REAL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monthly_usage (
    subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month)
);
