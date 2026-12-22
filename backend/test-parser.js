import { validateSQL } from "./src/services/query.service.js";

const queries = [
    "SELECT * FROM customers",
    "SELECT name FROM customers WHERE city = 'Pune'",
    'SELECT name FROM customers WHERE city = "Pune"',
    "UPDATE customers SET city = 'Pune'",
    "DROP TABLE customers",
    "SELECT * FROM customers; SELECT * FROM orders"
];

for (const sql of queries) {
    try {
        const result = validateSQL(sql);
        console.log("ACCEPTED:", result);
    } catch (error) {
        console.log("REJECTED:", sql);
        console.log("Reason:", error.message);
    }

    console.log("----------------------");
}
