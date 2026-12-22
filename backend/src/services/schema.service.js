import pool from "../config/db.js";

export const getDatabaseSchema = async () => {
    const query = `
        SELECT
            c.table_name,
            c.column_name,
            c.data_type,
            CASE
                WHEN pk.column_name IS NOT NULL THEN true
                ELSE false
            END AS is_primary_key,
            fk.foreign_table_name,
            fk.foreign_column_name
        FROM information_schema.columns c

        LEFT JOIN (
            SELECT
                ku.table_name,
                ku.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage ku
                ON tc.constraint_name = ku.constraint_name
                AND tc.table_schema = ku.table_schema
                AND tc.table_name = ku.table_name
            WHERE tc.constraint_type = 'PRIMARY KEY'
                AND tc.table_schema = 'public'
        ) pk
            ON c.table_name = pk.table_name
            AND c.column_name = pk.column_name

        LEFT JOIN (
            SELECT
                ku.table_name,
                ku.column_name,
                ccu.table_name AS foreign_table_name,
                ccu.column_name AS foreign_column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage ku
                ON tc.constraint_name = ku.constraint_name
                AND tc.table_schema = ku.table_schema
            JOIN information_schema.constraint_column_usage ccu
                ON tc.constraint_name = ccu.constraint_name
                AND tc.table_schema = ccu.table_schema
            WHERE tc.constraint_type = 'FOREIGN KEY'
                AND tc.table_schema = 'public'
        ) fk
            ON c.table_name = fk.table_name
            AND c.column_name = fk.column_name

        WHERE c.table_schema = 'public'
        ORDER BY c.table_name, c.ordinal_position;
    `;

    const result = await pool.query(query);

    const schema = {};

    for (const row of result.rows) {
        if (!schema[row.table_name]) {
            schema[row.table_name] = [];
        }

        schema[row.table_name].push({
            column: row.column_name,
            type: row.data_type,
            primaryKey: row.is_primary_key,
            foreignKey: row.foreign_table_name
                ? {
                    table: row.foreign_table_name,
                    column: row.foreign_column_name,
                }
                : null,
        });
    }

    return schema;
};
