# frozen_string_literal: true

require_relative 'manifest_identity'
require_relative 'manifest_report'

module NativeCoverage
  # Cross-checks downloaded claims with the selected job, attempt and checkout log.
  class Verification
    attr_reader :manifest, :checkout, :matching

    def initialize(selection, context, logs)
      @selection = selection
      @context = context
      @logs = logs
      @matching = false
    end

    def check(directory)
      @checkout = logged_checkout
      path = File.join(directory, 'manifest.json')
      return legacy(directory) unless File.file?(path)

      @manifest = JSON.parse(File.read(path))
      ManifestIdentity.new(@manifest, @selection, @context, @checkout).check!
      passed = ManifestReport.new(@manifest, directory).check
      @matching = matches_head?
      passed && @matching && @selection.job['conclusion'] == 'success'
    rescue KeyError, JSON::ParserError, TypeError, NoMethodError => e
      raise Error, "Invalid report manifest: #{e.message}"
    end

    private

    def logged_checkout
      clean = @logs.gsub(/\e\[[\d;]*m/, '').gsub(/^\d{4}-\d\d-\d\dT[^ ]+ /, '')
      hashes = clean.scan(/git log -1 --format=['"]?%H['"]?\n([0-9a-f]{40})\b/).flatten.uniq
      hashes.one? ? hashes.first : nil
    end

    def matches_head?
      @checkout == @context.head || @manifest.dig('github', 'pull_request', 'head_sha') == @context.head
    end

    def legacy(directory)
      @manifest = { 'legacy' => true, 'complete' => false }
      @matching = @checkout == @context.head
      raise Error, 'Legacy report is missing its index' unless File.file?(File.join(directory, 'index.html'))
      return false unless legacy_upload?

      @manifest['complete'] = @selection.job['conclusion'] == 'success'
      # Legacy reports predate policy enforcement; display their original status.
      @matching && @manifest['complete']
    end

    def legacy_upload?
      @checkout && @logs.include?("Artifact ID #{@selection.artifact.fetch('id')}") &&
        @selection.run['event'] != 'pull_request' && @checkout == @selection.run['head_sha']
    end
  end
end
