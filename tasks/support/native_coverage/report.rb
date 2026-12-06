# frozen_string_literal: true

require 'English'
require 'fileutils'
require 'tmpdir'
require 'digest'
require 'time'
require_relative 'commands'
require_relative 'policy'
require_relative 'context'
require_relative 'github'
require_relative 'selection'
require_relative 'archive'
require_relative 'verification'
require_relative 'display'

module NativeCoverage
  # Downloads a selected report without compiling or loading Convolver.
  class Report
    def initialize(root, commands: Commands.new(root), environment: ENV, output: $stdout)
      @root = root
      @commands = commands
      @environment = environment
      @output = output
    end

    def run
      @context = Context.new(@commands, @environment)
      @github = Github.new(@context.repository, @commands)
      @selection = Selection.new(@github, @context)
      message = @selection.resolve
      describe_selection(message)
      message ? 2 : retrieve
    rescue Error, SystemCallError => e
      @output.puts(e.message)
      @output.puts("CI: https://github.com/#{@context.repository}/actions") if @context
      1
    end

    private

    def describe_selection(message)
      @output.puts("Repository: #{@context.repository}; HEAD: #{@context.head}")
      @output.puts('WARNING: uncommitted changes are outside this report') if @context.dirty
      @output.puts(@selection.run ? @selection.run.fetch('html_url') : "https://github.com/#{@context.repository}/actions")
      @output.puts(message) if message
    end

    def retrieve
      parent = destination_parent
      FileUtils.mkdir_p(parent)
      Dir.mktmpdir('.download-', parent) { |temporary| download(temporary, parent) }
    end

    def destination_parent
      File.join(@root, 'coverage/ci', @context.repository, @selection.run.fetch('id').to_s,
                "attempt-#{@selection.attempt}")
    end

    def download(temporary, parent)
      archive = File.join(temporary, 'artifact.zip')
      @github.download(@selection.artifact.fetch('id'), archive)
      directory = File.join(temporary, 'report')
      FileUtils.mkdir_p(directory)
      Archive.new(archive, @selection.artifact).extract(directory)
      verify_and_save(directory, parent)
    end

    def verify_and_save(directory, parent)
      verification = Verification.new(@selection, @context, @github.logs(@selection.job.fetch('id')))
      valid = verification.check(directory)
      File.write(File.join(directory, 'retrieval.json'), JSON.pretty_generate(provenance))
      destination = install(directory, parent)
      describe_report(verification, destination)
      valid ? 0 : 2
    end

    def provenance
      { 'run' => @selection.run, 'job' => @selection.job, 'artifact' => @selection.artifact,
        'retrieved_at' => Time.now.utc.iso8601, 'local_head' => @context.head, 'dirty' => @context.dirty }
    end

    def install(directory, parent)
      destination = File.join(parent, @selection.artifact.fetch('id').to_s)
      # A repeat fetch uses a new directory rather than modifying a previously viewed report.
      destination = "#{destination}-#{Time.now.to_i}-#{Process.pid}" if File.exist?(destination)
      File.rename(directory, destination)
      destination
    end

    def describe_report(verification, directory)
      Display.new(@output, @selection).report(verification, directory)
      index = File.join(directory, 'index.html')
      @output.puts("Report: #{File.file?(index) ? index : directory}")
      open_report(index) if @context.open_report && File.file?(index)
    end

    def open_report(index)
      opener = RUBY_PLATFORM.include?('darwin') ? 'open' : 'xdg-open'
      @commands.capture(opener, index)
    rescue Error => e
      @output.puts("Report saved; could not open browser: #{e.message}")
    end
  end
end
