export async function uploadArtifact(
  name: string,
  paths: string[],
  options: { retentionDays: number },
): Promise<number> {
  const { DefaultArtifactClient } = await import('@actions/artifact')
  const artifactClient = new DefaultArtifactClient()
  const { id } = await artifactClient.uploadArtifact(name, paths, options)
  return id
}
