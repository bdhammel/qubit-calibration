# Tool Quirks

Known behavioral quirks in the MCP filesystem tools. Check here before scripting against them.

## edit_file — dollar-sign stripping

`Filesystem:edit_file` strips one outer pair of `$` from the `newText` field before writing to disk.

| You write in newText | Lands on disk |
|---|---|
| `$$...$$` | `$...$` |
| `$$$....$$$` | `$$...$$` |
| `$$x = 1$$` | `$x = 1$` |

**Workaround:** When patching math into an existing file via `edit_file`, wrap with one extra `$` on each side.  
**Simpler alternative:** Use `write_file` to create or fully overwrite the file — no stripping occurs.

This quirk does not affect reads, only `edit_file` writes.

## See also

- [[Index]] — vault entry point
