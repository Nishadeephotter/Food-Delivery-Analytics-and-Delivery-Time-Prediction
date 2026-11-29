-- Food Delivery Analytics: SQL practice script
-- Dialect: MySQL 8+. Import the CSV files into the matching tables first.

CREATE DATABASE IF NOT EXISTS food_delivery_analytics;
USE food_delivery_analytics;

CREATE TABLE restaurants (
    restaurant_id VARCHAR(10) PRIMARY KEY,
    restaurant_name VARCHAR(100),
    primary_cuisine VARCHAR(50),
    restaurant_rating DECIMAL(2,1)
);

CREATE TABLE delivery_partners (
    delivery_partner_id VARCHAR(10) PRIMARY KEY,
    partner_experience_months INT,
    vehicle_type VARCHAR(20)
);

CREATE TABLE food_delivery_orders (
    order_id VARCHAR(12) PRIMARY KEY,
    order_date DATE,
    order_hour INT,
    city VARCHAR(50),
    restaurant_id VARCHAR(10),
    delivery_partner_id VARCHAR(10),
    cuisine VARCHAR(50),
    order_value_inr DECIMAL(10,2),
    discount_pct DECIMAL(4,2),
    payment_method VARCHAR(20),
    distance_km DECIMAL(5,2),
    traffic_level VARCHAR(20),
    weather VARCHAR(20),
    prep_time_min DECIMAL(5,1),
    partner_experience_months INT,
    is_weekend TINYINT,
    is_peak_hour TINYINT,
    delivery_time_min DECIMAL(5,1),
    customer_rating INT,
    is_delayed TINYINT,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(restaurant_id),
    FOREIGN KEY (delivery_partner_id) REFERENCES delivery_partners(delivery_partner_id)
);

-- DDL: add a useful column and index
ALTER TABLE food_delivery_orders ADD COLUMN order_month INT;
CREATE INDEX idx_city_date ON food_delivery_orders(city, order_date);

-- DML examples
-- UPDATE food_delivery_orders SET customer_rating = 5 WHERE order_id = 'O000001';
-- DELETE FROM food_delivery_orders WHERE order_id = 'O000001';

-- DQL 1: total orders, gross order value and average basket value
SELECT COUNT(*) AS total_orders,
       ROUND(SUM(order_value_inr), 2) AS total_order_value,
       ROUND(AVG(order_value_inr), 2) AS average_order_value
FROM food_delivery_orders;

-- DQL 2: city-level performance
SELECT city, COUNT(*) AS orders,
       ROUND(AVG(delivery_time_min), 1) AS avg_delivery_min,
       ROUND(AVG(customer_rating), 2) AS avg_rating
FROM food_delivery_orders
GROUP BY city
ORDER BY orders DESC;

-- DQL 3: cuisine demand
SELECT cuisine, COUNT(*) AS order_count,
       ROUND(SUM(order_value_inr), 2) AS order_value
FROM food_delivery_orders
GROUP BY cuisine
ORDER BY order_count DESC;

-- DQL 4: delay rate by traffic
SELECT traffic_level, COUNT(*) AS total_orders,
       SUM(is_delayed) AS delayed_orders,
       ROUND(100.0 * AVG(is_delayed), 2) AS delay_percentage
FROM food_delivery_orders
GROUP BY traffic_level
ORDER BY delay_percentage DESC;

-- DQL 5: busiest ordering hours
SELECT order_hour, COUNT(*) AS order_count
FROM food_delivery_orders
GROUP BY order_hour
ORDER BY order_count DESC;

-- DQL 6: top restaurants
SELECT r.restaurant_name, r.primary_cuisine,
       COUNT(o.order_id) AS total_orders,
       ROUND(AVG(o.customer_rating),2) AS avg_customer_rating
FROM restaurants r
JOIN food_delivery_orders o ON r.restaurant_id = o.restaurant_id
GROUP BY r.restaurant_id, r.restaurant_name, r.primary_cuisine
ORDER BY total_orders DESC
LIMIT 10;

-- DQL 7: CASE expression for delivery buckets
SELECT CASE
         WHEN delivery_time_min <= 30 THEN 'Fast'
         WHEN delivery_time_min <= 45 THEN 'On time'
         ELSE 'Delayed'
       END AS delivery_bucket,
       COUNT(*) AS orders
FROM food_delivery_orders
GROUP BY delivery_bucket;

-- DQL 8: subquery - orders above average delivery time
SELECT order_id, city, delivery_time_min
FROM food_delivery_orders
WHERE delivery_time_min > (SELECT AVG(delivery_time_min) FROM food_delivery_orders);

-- DQL 9: window function - rank restaurants by order volume
SELECT restaurant_id, total_orders,
       DENSE_RANK() OVER (ORDER BY total_orders DESC) AS order_rank
FROM (
    SELECT restaurant_id, COUNT(*) AS total_orders
    FROM food_delivery_orders
    GROUP BY restaurant_id
) x;

-- TCL: transaction example (run carefully on a practice database)
START TRANSACTION;
UPDATE food_delivery_orders
SET customer_rating = 4
WHERE order_id = 'O000002';
-- COMMIT;   -- use COMMIT to save
-- ROLLBACK; -- use ROLLBACK to undo instead

-- DCL examples (requires suitable database privileges)
-- CREATE USER 'analyst_user'@'localhost' IDENTIFIED BY 'ChangeThisPassword!';
-- GRANT SELECT ON food_delivery_analytics.* TO 'analyst_user'@'localhost';
-- REVOKE SELECT ON food_delivery_analytics.* FROM 'analyst_user'@'localhost';