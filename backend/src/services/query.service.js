import pool from "../config/db.js";
import { parse } from "pgsql-ast-parser";
import { getDatabaseSchema } from "./schema.service.js";


export const normalizeSQLQuotes = (sql) => {
    return sql.replace(
        /"([^"]*)"/g,
        (match, value) => `'${value.replace(/'/g, "''")}'`
    );
};

// Validate generated SQL
export const validateSQL = (sql) => {
    if (!sql || typeof sql !== "string" || !sql.trim()) {
        throw new Error("SQL query cannot be empty");
    }

    const query = sql.trim();

    if (query.length > 10000) {
        throw new Error("SQL query is too long");
    }

    // Only SELECT and WITH queries are allowed
    if (!/^(SELECT|WITH)\b/i.test(query)) {
        throw new Error("Only SELECT queries are allowed");
    }

    // Reject multiple SQL statements
    const withoutTrailingSemicolon = query.replace(/;\s*$/, "");

    if (withoutTrailingSemicolon.includes(";")) {
        throw new Error("Multiple SQL statements are not allowed");
    }

    // Reject potentially modifying or administrative operations
    const forbiddenKeywords = [
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "TRUNCATE",
        "CREATE",
        "GRANT",
        "REVOKE",
        "COPY",
        "CALL",
        "DO"
    ];

    const keywordPattern = new RegExp(
        `\\b(${forbiddenKeywords.join("|")})\\b`,
        "i"
    );

    if (keywordPattern.test(query)) {
        throw new Error("SQL contains a forbidden operation");
    }

    // Prevent SELECT INTO and row-locking queries
    if (/\bINTO\b|\bFOR\s+(UPDATE|SHARE)\b/i.test(query)) {
        throw new Error("SELECT INTO and row-locking queries are not allowed");
    }

    // Parse SQL using PostgreSQL parser
    try {
        const parsedQuery = parse(query);

        if (parsedQuery.length !== 1) {
            throw new Error("Only one SQL statement is allowed");
        }

        const statement = parsedQuery[0];

        if (!statement || statement.type !== "select") {
            throw new Error("Only SELECT queries are allowed");
        }

    } catch (error) {
        throw new Error(`Invalid SQL syntax: ${error.message}`);
    }

    return query;
};


// Validate table and column references against the database schema
export const validateSchema = async (sql) => {

    const parsedQuery = parse(sql);
    const schema = await getDatabaseSchema();

    const statement = parsedQuery[0];

    if (statement.type !== "select") {
        throw new Error("Only SELECT queries are allowed");
    }

    // Build table and alias lookup
    const tables = new Map();
    const aliases = new Map();

    for (const item of statement.from || []) {

        if (item.type !== "table") {
            throw new Error(
                "Schema validation currently supports direct table references only"
            );
        }

        const tableName = item.name.name.toLowerCase();
        const alias = (item.name.alias || tableName).toLowerCase();

        if (!schema[tableName]) {
            throw new Error(`Table does not exist: ${tableName}`);
        }

        tables.set(tableName, schema[tableName]);
        aliases.set(alias, tableName);
    }

    if (tables.size === 0) {
        throw new Error("No valid table found in query");
    }

    // Collect column references from the SQL AST
    const references = [];

    const collectReferences = (node) => {

        if (!node || typeof node !== "object") {
            return;
        }

        if (Array.isArray(node)) {
            for (const item of node) {
                collectReferences(item);
            }
            return;
        }

        if (node.type === "select" && node !== statement) {
            return;
        }

        if (node.type === "ref") {
            references.push(node);
            return;
        }

        for (const value of Object.values(node)) {
            collectReferences(value);
        }
    };

    collectReferences(statement);

    // Validate every column reference
    for (const ref of references) {

        const columnName = ref.name?.toLowerCase();

        // Ignore SELECT * and table.* references
        if (!columnName || columnName === "*") {
            continue;
        }

        if (ref.table?.name) {

            const qualifier = ref.table.name.toLowerCase();
            const actualTable = aliases.get(qualifier);

            if (!actualTable) {
                throw new Error(
                    `Unknown table or alias: ${qualifier}`
                );
            }

            const columns = tables.get(actualTable);

            const exists = columns.some(
                column => column.column.toLowerCase() === columnName
            );

            if (!exists) {
                throw new Error(
                    `Column '${columnName}' does not exist in table '${actualTable}'`
                );
            }

        } else {

            // Find which tables contain this unqualified column
            const matchingTables = [];

            for (const [tableName, columns] of tables.entries()) {

                const exists = columns.some(
                    column => column.column.toLowerCase() === columnName
                );

                if (exists) {
                    matchingTables.push(tableName);
                }
            }

            if (matchingTables.length === 0) {
                throw new Error(
                    `Column '${columnName}' does not exist in the selected tables`
                );
            }

            if (matchingTables.length > 1) {
                throw new Error(
                    `Ambiguous column reference: '${columnName}'`
                );
            }
        }
    }

    return true;
};


// Execute validated SQL safely
export const executeSQL = async (sql) => {
    // const normalizedSQL = normalizeSQLQuotes(sql);

    const validatedQuery = validateSQL(sql);

    await validateSchema(validatedQuery);

    const client = await pool.connect();

    let transactionStarted = false;

    try {
        // Start a read-only transaction
        await client.query("BEGIN READ ONLY");
        transactionStarted = true;

        // Limit query execution time to 5 seconds
        await client.query(
            "SET LOCAL statement_timeout = '5000ms'"
        );

        // Execute SQL
        const result = await client.query(validatedQuery);

        await client.query("COMMIT");
        transactionStarted = false;

        return {
            rows: result.rows,
            rowCount: result.rowCount
        };

    } catch (error) {

        if (transactionStarted) {
            try {
                await client.query("ROLLBACK");
            } catch (rollbackError) {
                console.error("Rollback failed:", rollbackError.message);
            }
        }

        throw error;

    } finally {
        client.release();
    }
};
