import {
    validateSQL,
    validateSchema
} from "./src/services/query.service.js";

const queries = [

    // Valid query
    "SELECT name FROM customers",

    // Valid join
    `SELECT T1.name
     FROM customers AS T1
     JOIN orders AS T2
     ON T1.id = T2.customer_id
     WHERE T2.status = 'completed'`,

    // Invalid column
    "SELECT citation_num FROM orders",

    // Invalid table
    "SELECT name FROM unknown_table",

    // Invalid alias
    "SELECT T2.name FROM customers AS T1"
];

for (const sql of queries) {

    try {
        const validated = validateSQL(sql);

        await validateSchema(validated);

        console.log("PASSED:", sql);

    } catch (error) {
        console.log("REJECTED:", sql);
        console.log("Reason:", error.message);
    }

    console.log("-------------------------");
}
