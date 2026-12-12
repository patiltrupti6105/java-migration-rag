# Java 8 to Java 17: starter migration notes

These notes summarize a few migration topics to help the first version of the assistant answer with a source. Consult the linked Oracle guide for the full details before changing a production application.

## Internal JDK APIs and reflection

Java 17 strongly encapsulates JDK internals by default. Libraries that use reflection to access non-public members of JDK packages can fail with `InaccessibleObjectException`. Prefer supported Java APIs and updated library versions. Oracle describes `--add-opens` and `--add-exports` as compatibility options for specific cases; use them carefully because they keep code dependent on internal APIs.

## Runtime layout and removed files

The modular runtime image introduced after Java 8 changed the JDK layout. Applications and tools should not assume that `rt.jar` or `tools.jar` exists. For example, resources can use `jrt:` URLs instead of `jar:` URLs.

## Migration approach

Oracle notes that each Java SE release can introduce binary, source, or behavioral incompatibilities. Review removed or changed APIs, tools, and components, then compile and run the application on the target JDK and address observed issues.

## Source

Oracle, *Migrating From JDK 8 to Later JDK Releases*, Java SE 17 Migration Guide: https://docs.oracle.com/en/java/javase/17/migrate/migrating-jdk-8-later-jdk-releases.html
