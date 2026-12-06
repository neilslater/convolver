# frozen_string_literal: true

module NativeCoverage
  # Validates declared contents and recomputes the policy from authenticated counts.
  class ManifestReport
    def initialize(manifest, directory)
      @manifest = manifest
      @directory = directory
    end

    def check
      validate_required!
      @manifest.fetch('files').each { |name, digest| verify_file!(name, digest) }
      return false unless @manifest['complete'] == true

      validate_stages!
      policy = Policy.new(JSON.parse(File.read(File.join(@directory, 'summary.json')))).result
      raise Error, 'Policy result disagrees with report counts' unless policy == @manifest['policy']

      policy['passed']
    end

    private

    def validate_required!
      return unless @manifest['complete']
      return if (%w[index.html summary.json] - @manifest.fetch('files').keys).empty?

      raise Error, 'Complete report is missing required file digests'
    end

    def validate_stages!
      return if @manifest.fetch('stages').values_at('build', 'test', 'report') == [0, 0, 0]

      raise Error, 'Complete report has unsuccessful stages'
    end

    def verify_file!(name, digest)
      raise Error, 'Unsafe manifest path' unless name.match?(/\A[\w.-]+\z/) && !%w[. .. manifest.json].include?(name)

      path = File.join(@directory, name)
      return if File.file?(path) && Digest::SHA256.file(path).hexdigest == digest

      raise Error, "Missing or changed report file: #{name}"
    end
  end
end
